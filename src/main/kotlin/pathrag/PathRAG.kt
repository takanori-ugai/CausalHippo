package pathrag

import io.github.oshai.kotlinlogging.KotlinLogging
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import lightrag.utils.writeStorageFileAtomically
import pathrag.base.AddonParams
import pathrag.base.BaseGraphStorage
import pathrag.base.BaseKVStorage
import pathrag.base.BaseVectorStorage
import pathrag.base.ExtraConfig
import pathrag.base.GlobalConfig
import pathrag.base.QueryParam
import pathrag.base.runBlockingMaybe
import pathrag.llm.defaultEmbeddingFunc
import pathrag.llm.ollamaComplete
import pathrag.llm.openAiComplete
import pathrag.operate.chunkingByTokenSize
import pathrag.operate.extractEntities
import pathrag.operate.extractKeywords
import pathrag.operate.generateAnswerFromContext
import pathrag.operate.kgQuery
import pathrag.operate.renderGraphContext
import pathrag.storage.JsonKVStorage
import pathrag.storage.MongoGraphStorage
import pathrag.storage.MongoKVStorage
import pathrag.storage.MongoVectorStorage
import pathrag.storage.NanoVectorDBStorage
import pathrag.storage.Neo4jKVStorage
import pathrag.storage.Neo4jStorage
import pathrag.storage.Neo4jVectorStorage
import pathrag.storage.NetworkXStorage
import pathrag.utils.ResponseCache
import pathrag.utils.computeMdHashId
import pathrag.utils.cosineSimilarity
import pathrag.utils.entityVectorData
import pathrag.utils.relationshipVectorData
import pathrag.utils.relationshipVectorId
import shared.chunking.truncateTextByTokenSize
import shared.config.CommonRagConfigLoader
import shared.rag.CommonRag
import shared.rag.spi.persistence.GraphEdgeRecord
import shared.rag.spi.persistence.GraphNodeRecord
import shared.rag.spi.persistence.GraphSnapshot
import shared.rag.spi.persistence.KvSnapshot
import shared.rag.spi.persistence.PersistenceManifest
import shared.rag.spi.persistence.PersistenceSession
import shared.rag.spi.persistence.VectorRecord
import shared.rag.spi.persistence.VectorSnapshot
import shared.rag.spi.persistence.isolatedCheckpointSession
import tools.jackson.core.type.TypeReference
import tools.jackson.module.kotlin.jacksonObjectMapper
import java.io.File
import java.time.Instant
import java.time.LocalDateTime
import java.time.format.DateTimeFormatter

private fun pathRagSetting(name: String): String? = System.getProperty(name)?.takeIf { it.isNotBlank() } ?: System.getenv(name)

private fun pathRagSetting(
    name: String,
    runtimeSettings: Map<String, String>,
): String? = runtimeSettings[name]?.takeIf { it.isNotBlank() } ?: pathRagSetting(name)

private fun defaultPathRagWorkingDir(): String =
    "./PathRAG_cache_" +
        LocalDateTime
            .now()
            .format(DateTimeFormatter.ofPattern("yyyy-MM-dd-HH-mm-ss"))

private val wordRegex = Regex("\\w+")

/**
 * Core Kotlin implementation of PathRAG that handles ingestion and query flows.
 */
class PathRAG(
    private val workingDir: String = defaultPathRagWorkingDir(),
    private val kvStorage: String = "JsonKVStorage",
    private val vectorStorage: String = "NanoVectorDBStorage",
    private val graphStorage: String = "NetworkXStorage",
    private val chunkTokenSize: Int = 1200,
    private val chunkOverlapTokenSize: Int = 100,
    private val language: String = pathRagSetting("LANGUAGE") ?: "English",
    private val keywordExamples: String =
        (pathRagSetting("KEYWORDS_EXAMPLES") ?: "")
            .ifBlank {
                pathrag.prompt.Prompts.KEYWORDS_EXTRACTION_EXAMPLES
                    .joinToString("\n")
            },
    private val similarityCheckPrompt: String = pathRagSetting("SIMILARITY_CHECK_PROMPT") ?: pathrag.prompt.Prompts.SIMILARITY_CHECK,
    private val embeddingCacheConfig: Map<String, Any?> =
        mapOf(
            "enabled" to (pathRagSetting("EMBEDDING_CACHE_ENABLED")?.toBoolean() ?: false),
            "similarity_threshold" to (pathRagSetting("EMBEDDING_CACHE_SIM_THRESHOLD")?.toDoubleOrNull() ?: 0.95),
            "use_llm_check" to (pathRagSetting("EMBEDDING_CACHE_USE_LLM_CHECK")?.toBoolean() ?: false),
        ),
    private val highLevelKeywords: List<String> =
        pathRagSetting("HIGH_LEVEL_KEYWORDS")
            ?.split(",")
            ?.map { it.trim() }
            ?.filter { it.isNotBlank() }
            ?: emptyList(),
    private val lowLevelKeywords: List<String> =
        pathRagSetting("LOW_LEVEL_KEYWORDS")
            ?.split(",")
            ?.map { it.trim() }
            ?.filter { it.isNotBlank() }
            ?: emptyList(),
    private val clearCacheOnStart: Boolean = false,
    private val addonParams: AddonParams =
        AddonParams(
            entityTypes = pathRagSetting("ENTITY_TYPES")?.split(",")?.map { it.trim() } ?: emptyList(),
            language = language, // follow top-level language
            exampleNumber = pathRagSetting("KEYWORD_EXAMPLE_COUNT")?.toIntOrNull() ?: 3,
        ),
    private val extraConfig: ExtraConfig = ExtraConfig(),
    private val runtimeSettings: Map<String, String> = emptyMap(),
    private val persistenceSession: PersistenceSession? = null,
    private val useUnifiedSpiForRetrievalAndIndex: Boolean = false,
    private val persistenceNamespacePrefix: String = "pathrag",
) : CommonRag<QueryParam, String>,
    AutoCloseable {
    private val logger = KotlinLogging.logger("PathRAG")
    private val objectMapper = jacksonObjectMapper()
    private val llmProvider: String = pathRagSetting("LLM_PROVIDER", runtimeSettings)?.lowercase() ?: "openai"
    private val llmModelName: String =
        when (llmProvider) {
            "ollama" -> pathRagSetting("OLLAMA_MODEL", runtimeSettings) ?: "llama3"
            else -> pathRagSetting("OPENAI_MODEL", runtimeSettings) ?: "gpt-4o-mini"
        }

    companion object {
        /**
         * Build a PathRAG instance from a common multi-module JSON config file.
         */
        fun fromCommonConfig(
            configPath: String,
            workingDirOverride: String? = null,
        ): PathRAG {
            val commonConfig = CommonRagConfigLoader.load(configPath)
            val settings = commonConfig.toPathRagConfig()
            val runtimeSettings = settings.toRuntimeSettingsMap()
            return PathRAG(
                workingDir = workingDirOverride ?: settings.workingDir ?: defaultPathRagWorkingDir(),
                kvStorage = settings.kvStorage ?: "JsonKVStorage",
                vectorStorage = settings.vectorStorage ?: "NanoVectorDBStorage",
                graphStorage = settings.graphStorage ?: "NetworkXStorage",
                chunkTokenSize = settings.chunkTokenSize ?: 1200,
                chunkOverlapTokenSize = settings.chunkOverlapTokenSize ?: 100,
                language = settings.language ?: pathRagSetting("LANGUAGE", runtimeSettings) ?: "English",
                runtimeSettings = runtimeSettings,
            )
        }
    }

    private fun clearResponseCacheFile() {
        if (!clearCacheOnStart) return
        val cachePath = "$workingDir/llm_cache.json"
        val cacheFile = java.io.File(cachePath)
        try {
            if (cacheFile.exists()) {
                if (!cacheFile.delete()) {
                    logger.warn { "Failed to delete cache file: $cachePath" }
                }
            }
        } catch (e: SecurityException) {
            logger.warn(e) { "Security manager denied access to cache file: $cachePath" }
        }
    }

    private val embeddingFunc = defaultEmbeddingFunc(runtimeSettings)
    private val llmModelFunc = modelFunction(llmModelName)
    private fun modelFunction(modelName: String): suspend (String, String?, List<Map<String, String>>, Boolean, Boolean, Int?, Any?) -> String =
        when (llmProvider) {
            "ollama" -> { prompt, system, history, keyword, stream, maxTokens, hashingKv ->
                ollamaComplete(
                    modelName,
                    prompt,
                    systemPrompt = system,
                    historyMessages = history,
                    keywordExtraction = keyword,
                    stream = stream,
                    maxTokens = maxTokens,
                    hashingKv = hashingKv,
                    runtimeSettings = runtimeSettings,
                )
            }

            else -> { prompt, system, history, keyword, stream, maxTokens, hashingKv ->
                openAiComplete(
                    modelName,
                    prompt,
                    systemPrompt = system,
                    historyMessages = history,
                    keywordExtraction = keyword,
                    stream = stream,
                    maxTokens = maxTokens,
                    hashingKv = hashingKv,
                    runtimeSettings = runtimeSettings,
                )
            }
        }

    private val globalConfigSnapshot =
        GlobalConfig(
            workingDir = workingDir,
            embeddingFunc = embeddingFunc,
            llmModelFunc = llmModelFunc,
            chunkTokenSize = chunkTokenSize,
            chunkOverlapTokenSize = chunkOverlapTokenSize,
            language = language,
            keywordsExamples = keywordExamples,
            embeddingCacheConfig = embeddingCacheConfig,
            addonParams = addonParams,
            llmModelName = llmModelName,
            similarityCheckPrompt = similarityCheckPrompt,
            fixedHighLevelKeywords = highLevelKeywords,
            fixedLowLevelKeywords = lowLevelKeywords,
        )

    private val llmResponseCache =
        run {
            clearResponseCacheFile()
            ResponseCache(globalConfig())
        }

    private val unifiedSpiSession = persistenceSession
    private val unifiedSpiEnabled = useUnifiedSpiForRetrievalAndIndex && unifiedSpiSession != null
    private val unifiedSpiNamespacePrefix = persistenceNamespacePrefix.trim().ifEmpty { "pathrag" }
    private val unifiedSpiGraphNamespace = "${unifiedSpiNamespacePrefix}_graph"
    private val unifiedSpiVectorNamespace = "${unifiedSpiNamespacePrefix}_vector"
    private val unifiedSpiChunksNamespace = "${unifiedSpiNamespacePrefix}_chunks"
    private val unifiedSpiDocumentsNamespace = "${unifiedSpiNamespacePrefix}_documents"
    private val unifiedSpiExtractionNamespace = "${unifiedSpiNamespacePrefix}_extraction"
    private val unifiedSpiMetadataNamespace = "${unifiedSpiNamespacePrefix}_metadata"
    private val indexMutex = Mutex()
    private var unifiedSpiInitialized = false
    private var pendingPublication: UnifiedPublication? = null
    private var capturePending = false

    private data class CustomKgEntity(
        val entityName: String,
        val entityType: String,
        val description: String,
        val sourceId: String,
    )

    data class CustomKgChunk(
        val content: String,
        val sourceId: String? = null,
    )

    data class CustomKgEntityInput(
        val entityName: String,
        val entityType: String = "UNKNOWN",
        val description: String = "",
        val sourceId: String = "",
    )

    private data class CustomKgRelationship(
        val srcId: String,
        val tgtId: String,
        val description: String,
        val keywords: String,
        val weight: Double,
        val sourceId: String,
    )

    data class CustomKgRelationshipInput(
        val srcId: String,
        val tgtId: String,
        val description: String = "",
        val keywords: String = "",
        val weight: Double = 1.0,
        val sourceId: String = "",
    )

    data class CustomKgPayload(
        val chunks: List<CustomKgChunk> = emptyList(),
        val entities: List<CustomKgEntityInput> = emptyList(),
        val relationships: List<CustomKgRelationshipInput> = emptyList(),
    )

    /**
     * Create a key-value storage instance for the given namespace using the configured KV backend.
     *
     * @param namespace Namespace identifier used to scope stored entries.
     * @return A configured `BaseKVStorage<Map<String, Any>>` for storing document maps.
     * @throws IllegalStateException If the configured KV backend (`kvStorage`) is unknown.
     */
    private fun createKvStorage(namespace: String): BaseKVStorage<Map<String, Any>> =
        when (kvStorage) {
            "JsonKVStorage" -> JsonKVStorage(namespace, globalConfig(), embeddingFunc)
            "Neo4jKVStorage" -> Neo4jKVStorage(namespace, globalConfig())
            "MongoKVStorage" -> MongoKVStorage(namespace, globalConfig())
            else -> error("Unknown kv storage: $kvStorage")
        }

    /**
     * Selects and creates a vector storage implementation for the provided namespace using the configured backend.
     *
     * @param namespace The namespace used to scope the vector storage (e.g., a logical database/collection prefix).
     * @return A configured `BaseVectorStorage` implementation for the given namespace.
     * @throws IllegalStateException If `vectorStorage` is not a recognized backend.
     */
    private fun createVectorStorage(namespace: String): BaseVectorStorage =
        when (vectorStorage) {
            "NanoVectorDBStorage" -> NanoVectorDBStorage(namespace, globalConfig(), embeddingFunc)
            "Neo4jVectorStorage" -> Neo4jVectorStorage(namespace, globalConfig(), embeddingFunc)
            "MongoVectorStorage" -> MongoVectorStorage(namespace, globalConfig(), embeddingFunc)
            else -> error("Unknown vector storage: $vectorStorage")
        }

    /**
     * Selects and constructs a graph storage implementation according to the configured `graphStorage` type.
     *
     * @param namespace Namespace/prefix used to initialize the selected graph storage.
     * @return An instance of `BaseGraphStorage` corresponding to the configured storage type.
     * @throws IllegalStateException If `graphStorage` is not a recognized storage identifier.
     */
    private fun createGraphStorage(namespace: String): BaseGraphStorage =
        when (graphStorage) {
            "NetworkXStorage" -> NetworkXStorage(namespace, globalConfig(), embeddingFunc)
            "Neo4jStorage" -> Neo4jStorage(namespace, globalConfig())
            "MongoGraphStorage" -> MongoGraphStorage(namespace, globalConfig(), embeddingFunc)
            else -> error("Unknown graph storage: $graphStorage")
        }

    private val fullDocs: BaseKVStorage<Map<String, Any>> = createKvStorage("full_docs")

    // Document and chunk completion markers are separate from the stored text.
    private val extracted: BaseKVStorage<Map<String, Any>> = createKvStorage("completed_extraction")
    private val textChunks: BaseKVStorage<Map<String, Any>> = createKvStorage("text_chunks")
    private var chunkEntityRelationGraph: BaseGraphStorage = createGraphStorage("chunk_entity_relation")
    private var entitiesVdb: BaseVectorStorage = createVectorStorage("entities_vdb")
    private var relationshipsVdb: BaseVectorStorage = createVectorStorage("relationships_vdb")
    private var chunksVdb: BaseVectorStorage = createVectorStorage("chunks_vdb")

    init {
        if (unifiedSpiEnabled) {
            runBlockingMaybe {
                runCatching { ensureUnifiedSpiIndexInitialized() }
                    .onFailure { ex ->
                        logger.warn(ex) { "Unified SPI initialization failed for PathRAG; continuing with local storages." }
                    }
            }
        }
    }

    /**
     * Compose the runtime global configuration by merging the stored snapshot with additional configuration.
     *
     * The returned map contains the snapshot's keys combined with entries from `extraConfig`; keys present
     * in `extraConfig` override those from the snapshot.
     *
     * @return A map of configuration keys to values representing the merged global configuration.
     */
    private fun globalConfig(): Map<String, Any?> = globalConfigSnapshot.toMap(extraConfig.toMap())

    /**
     * Insert one or more documents into the store synchronously.
     *
     * The `stringOrStrings` argument may be a single document `String` or a collection of `String`s;
     * the input is normalized to one or more document texts and ingested into the system.
     *
     * @param stringOrStrings A single document string or a collection of document strings to insert.
     */
    fun insert(stringOrStrings: Any) = runBlockingMaybe { ainsert(stringOrStrings) }

    override fun upsert(data: String) = insert(data)

    override fun upsert(data: Collection<String>) = insert(data)

    /**
     * Expose the underlying graph storage for inspection.
     */
    fun graph(): BaseGraphStorage = chunkEntityRelationGraph

    /**
     * Insert one or more documents: chunk their text, extract entities and relationships, and persist
     * documents, chunks, entity nodes, and relationship vectors into the configured storages.
     *
     * @param stringOrStrings A single `String` or a `Collection` of `String` values to insert. Any other
     * value is treated as empty input and no action is taken.
     * @throws IllegalStateException If embedding generation or any storage upsert fails during insertion.
     */
    @Suppress("TooGenericExceptionCaught")
    suspend fun ainsert(stringOrStrings: Any) = indexMutex.withLock { insertDocuments(stringOrStrings) }

    private suspend fun insertDocuments(stringOrStrings: Any) {
        val inputs =
            when (stringOrStrings) {
                is String -> listOf(stringOrStrings)
                is Collection<*> -> stringOrStrings.filterIsInstance<String>()
                else -> emptyList()
            }
        if (inputs.isEmpty()) {
            logger.warn { "No documents provided for insertion." }
            return
        }
        val documents =
            inputs.associate { text ->
                val content = text.trim()
                computeMdHashId(content, prefix = "doc-") to mapOf("content" to content)
            }
        capturePendingPublication()
        val newDocIds = extracted.filterKeys(documents.keys.toList())
        val newDocs = documents.filterKeys { it in newDocIds }
        if (newDocs.isEmpty()) {
            flushPublication()
            return
        }
        val chunkMap = mutableMapOf<String, Map<String, Any>>()
        newDocs.forEach { (docKey, doc) ->
            val content = doc["content"] as String
            val chunks =
                chunkingByTokenSize(
                    content,
                    overlapTokenSize = chunkOverlapTokenSize,
                    maxTokenSize = chunkTokenSize,
                )
            chunks.forEach { chunk ->
                val content = (chunk["content"] as? String)?.trim().orEmpty()
                val id = computeMdHashId(content, prefix = "chunk-")
                chunkMap[id] = chunk + mapOf("content" to content, "full_doc_id" to docKey)
            }
        }
        val newChunkIds = textChunks.filterKeys(chunkMap.keys.toList())
        val newChunks = chunkMap.filterKeys { it in newChunkIds }
        val incompleteChunkIds = extracted.filterKeys(chunkMap.keys.toList())
        val pendingExtraction = chunkMap.filterKeys { it in incompleteChunkIds }
        val attempts = pendingExtraction.keys.map { "started-$it" }
        val missingAttempts = if (attempts.isEmpty()) emptySet() else extracted.filterKeys(attempts)
        try {
            if (pendingExtraction.isNotEmpty()) {
                chunkEntityRelationGraph =
                    extractEntities(
                        pendingExtraction,
                        chunkEntityRelationGraph,
                        entitiesVdb,
                        relationshipsVdb,
                        shared.eval.Swo69Protocol.extractionModel?.let { globalConfig() + ("llm_model_func" to modelFunction(it)) } ?: globalConfig(),
                        repairExistingVectors = missingAttempts.size < attempts.size,
                        beforeGraphWrite = {
                            chunksVdb.upsert(newChunks)
                            extracted.upsert(attempts.associateWith { mapOf("started" to true) })
                        },
                    )
                textChunks.upsert(newChunks)
                extracted.upsert(pendingExtraction.mapValues { mapOf("complete" to true) })
            }
            fullDocs.upsert(newDocs)
            extracted.upsert(newDocs.mapValues { mapOf("complete" to true) })
            if (unifiedSpiEnabled) publishUnifiedIndex()
        } catch (e: IllegalStateException) {
            logger.error(e) { "Failed to insert documents; embedding or storage update error occurred." }
            throw e
        }
    }

    override suspend fun aupsert(data: String) = ainsert(data)

    override suspend fun aupsert(data: Collection<String>) = ainsert(data)

    /**
     * Insert a pre-built custom knowledge graph payload into the PathRAG storages synchronously.
     *
     * @param customKg The payload containing chunks, entities, and relationships to upsert.
     */
    fun insertCustomKg(customKg: CustomKgPayload) = runBlockingMaybe { ainsertCustomKg(customKg) }

    /**
     * Accepts a legacy Map-based custom knowledge graph payload, converts it to a strongly-typed payload, and upserts
     * its chunks, entities, and relationships into storage.
     *
     * The map is expected to contain keys "chunks", "entities", and "relationships" with values structured like:
     * - "chunks": List of maps with keys "content" (String) and optional "sourceId" (String)
     * - "entities": List of maps with keys "entityName" (String), optional "entityType" (String),
     *   optional "description" (String), and optional "sourceId" (String)
     * - "relationships": List of maps with keys "srcId" (String), "tgtId" (String),
     *   and optional "description" (String), "keywords" (String), "weight" (Number), and "sourceId" (String)
     *
     * @param customKg A legacy Map representation of a custom KG payload matching the structure described above.
     */
    @Suppress("DEPRECATION")
    @Deprecated("Use insertCustomKg(CustomKgPayload) instead")
    fun insertCustomKg(customKg: Map<String, Any?>) = runBlockingMaybe { ainsertCustomKg(customKg.toCustomKgPayload()) }

    /**
     * Upserts the provided custom knowledge-graph payload into chunk, entity, and relationship stores.
     *
     * Processes chunks, entities, and relationships from the payload and persists them into the configured
     * vector, KV, and graph storages.
     *
     * @param customKg Payload containing lists of chunks, entity inputs, and relationship inputs to upsert.
     * @throws IllegalStateException if chunk upsertion fails due to an embedding or storage error.
     */
    suspend fun ainsertCustomKg(customKg: CustomKgPayload) =
        indexMutex.withLock {
            capturePendingPublication()
            val chunks = customKg.chunks
            val entities = customKg.entities.mapNotNull { it.toCustomEntity() }
            val relationships = customKg.relationships.mapNotNull { it.toCustomRelationship() }

            val chunkIdsBySource = mutableMapOf<String, String>()
            val chunkData =
                chunks.associate { chunk ->
                    val content = chunk.content.trim()
                    val id = computeMdHashId(content, prefix = "chunk-")
                    chunk.sourceId?.takeIf { it.isNotBlank() }?.let { chunkIdsBySource[it] = id }
                    id to mapOf("content" to content, "source_id" to chunk.sourceId.orEmpty())
                }
            if (chunkData.isNotEmpty()) {
                try {
                    chunksVdb.upsert(chunkData)
                    textChunks.upsert(chunkData)
                } catch (e: IllegalStateException) {
                    logger.error(e) { "Failed to insert custom KG chunks; embedding or storage update error occurred." }
                    throw e
                }
            }

            fun resolveSource(id: String): String = chunkIdsBySource[id] ?: id.ifBlank { "UNKNOWN" }

            val entityVectors =
                entities.associate { entity ->
                    val name = entity.entityName.trim('"').uppercase()
                    val nodeData =
                        mapOf(
                            "entity_type" to entity.entityType.ifBlank { "UNKNOWN" },
                            "description" to entity.description.ifBlank { "No description provided" },
                            "source_id" to resolveSource(entity.sourceId),
                        )
                    chunkEntityRelationGraph.upsertNode(name, nodeData)
                    computeMdHashId(name, prefix = "ent-") to entityVectorData(name, nodeData)
                }
            if (entityVectors.isNotEmpty()) entitiesVdb.upsert(entityVectors)

            val relationVectors =
                relationships.associate { rel ->
                    val src = rel.srcId.trim('"').uppercase()
                    val tgt = rel.tgtId.trim('"').uppercase()
                    val data =
                        mapOf(
                            "weight" to rel.weight,
                            "description" to rel.description,
                            "keywords" to rel.keywords,
                            "source_id" to resolveSource(rel.sourceId),
                        )
                    for (endpoint in listOf(src, tgt)) {
                        if (!chunkEntityRelationGraph.hasNode(endpoint)) {
                            chunkEntityRelationGraph.upsertNode(
                                endpoint,
                                mapOf("entity_type" to "UNKNOWN", "description" to "UNKNOWN", "source_id" to data.getValue("source_id")),
                            )
                        }
                    }
                    chunkEntityRelationGraph.upsertEdge(src, tgt, data)
                    relationshipVectorId(src, tgt) to relationshipVectorData(src, tgt, data)
                }
            if (relationVectors.isNotEmpty()) relationshipsVdb.upsert(relationVectors)
            if (unifiedSpiEnabled) {
                publishUnifiedIndex()
            }
        }

    /**
     * Convert this input into a CustomKgEntity when the input has a non-blank name.
     *
     * Trims `entityName` and returns `null` if the resulting name is blank; otherwise returns a
     * CustomKgEntity populated from this input's `entityName`, `entityType`, `description`, and `sourceId`.
     *
     * @return `CustomKgEntity` built from this input, or `null` if the trimmed `entityName` is blank.
     */
    private fun CustomKgEntityInput.toCustomEntity(): CustomKgEntity? {
        val name = entityName.trim().takeIf { it.isNotBlank() } ?: return null
        return CustomKgEntity(name, entityType, description, sourceId)
    }

    /**
     * Converts this input into a validated CustomKgRelationship.
     *
     * Returns a CustomKgRelationship when both source and target IDs are present (non-blank after trimming); otherwise returns `null`.
     *
     * @return A `CustomKgRelationship` built from this input if valid, `null` if either source or target ID is missing or blank.
     */
    private fun CustomKgRelationshipInput.toCustomRelationship(): CustomKgRelationship? {
        val src = srcId.trim().takeIf { it.isNotBlank() } ?: return null
        val tgt = tgtId.trim().takeIf { it.isNotBlank() } ?: return null
        return CustomKgRelationship(src, tgt, description, keywords, weight, sourceId)
    }

    /**
     * Converts a generic map-like payload into a CustomKgPayload.
     *
     * Parses optional "chunks", "entities", and "relationships" entries from the receiver when it is a Map.
     * - Chunks with blank or missing "content" are ignored.
     * - Entities require a non-blank "entity_name"; missing fields default to empty strings.
     * - Relationships require non-blank "src_id" and "tgt_id"; "weight" is parsed as a Double and defaults to 1.0 on parse failure.
     *
     * @return A CustomKgPayload containing parsed chunks, entities, and relationships. Returns an empty payload when the
     *         receiver is not a Map or no valid items are present.
     */
    private fun Any?.toCustomKgPayload(): CustomKgPayload {
        val map = this as? Map<*, *> ?: return CustomKgPayload()
        val chunkList =
            (map["chunks"] as? List<*>)
                ?.mapNotNull { item ->
                    (item as? Map<*, *>)?.let { chunk ->
                        val content = chunk["content"]?.toString()?.trim().orEmpty()
                        if (content.isBlank()) null else CustomKgChunk(content, chunk["source_id"]?.toString())
                    }
                }.orEmpty()
        val entities =
            (map["entities"] as? List<*>)
                ?.mapNotNull { item ->
                    (item as? Map<*, *>)?.let { ent ->
                        val name = ent["entity_name"]?.toString()?.trim().orEmpty()
                        if (name.isBlank()) {
                            null
                        } else {
                            CustomKgEntityInput(
                                entityName = name,
                                entityType = ent["entity_type"]?.toString().orEmpty(),
                                description = ent["description"]?.toString().orEmpty(),
                                sourceId = ent["source_id"]?.toString().orEmpty(),
                            )
                        }
                    }
                }.orEmpty()
        val relationships =
            (map["relationships"] as? List<*>)
                ?.mapNotNull { item ->
                    (item as? Map<*, *>)?.let { rel ->
                        val src = rel["src_id"]?.toString()?.trim().orEmpty()
                        val tgt = rel["tgt_id"]?.toString()?.trim().orEmpty()
                        if (src.isBlank() || tgt.isBlank()) {
                            null
                        } else {
                            CustomKgRelationshipInput(
                                srcId = src,
                                tgtId = tgt,
                                description = rel["description"]?.toString().orEmpty(),
                                keywords = rel["keywords"]?.toString().orEmpty(),
                                weight = rel["weight"]?.toString()?.toDoubleOrNull() ?: 1.0,
                                sourceId = rel["source_id"]?.toString().orEmpty(),
                            )
                        }
                    }
                }.orEmpty()
        return CustomKgPayload(chunkList, entities, relationships)
    }

    /**
     * Run a retrieval-augmented generation (RAG) query and return the model's response.
     *
     * @param query The user query or prompt text to execute against the knowledge graph and LLM.
     * @param param Additional query options (e.g., retrieval limits, filters, or response formatting).
     * @return The generated response text for the given query.
     */
    override fun query(
        query: String,
        param: QueryParam,
    ): String = runBlockingMaybe { aquery(query, param) }

    fun query(query: String): String = query(query, QueryParam())

    /**
     * Run a query against the knowledge graph and retrieval stores using the configured RAG mode and produce a textual response.
     *
     * @param query The user query to execute.
     * @param param Additional query options and controls (e.g., result limits, filters, and retrieval settings).
     * @return The generated response text for the given query.
     */
    override suspend fun aquery(
        query: String,
        param: QueryParam,
    ): String {
        if (unifiedSpiEnabled) {
            val context =
                try {
                    retrieveContextFromUnifiedSpi(query, param)
                } catch (ex: RuntimeException) {
                    if (ex is CancellationException || param.onlyNeedContext) throw ex
                    logger.warn(ex) { "PathRAG unified context retrieval failed; using the local index for the answer prompt." }
                    null
                }
            if (context != null) {
                return if (param.onlyNeedContext) context else answerFromContext(query, param, context)
            }
        }
        return kgQuery(
            query,
            chunkEntityRelationGraph,
            entitiesVdb,
            relationshipsVdb,
            textChunks,
            param,
            globalConfig(),
            llmModelFunc,
            llmResponseCache,
            contextLock = indexMutex,
        )
    }

    internal suspend fun answerFromContext(
        query: String,
        param: QueryParam,
        context: String,
    ): String = generateAnswerFromContext(query, param, context, llmModelFunc, llmResponseCache)

    suspend fun aquery(query: String): String = aquery(query, QueryParam())

    /**
     * Delete the entity with the given name and all of its relationships synchronously.
     *
     * @param entityName The name or identifier of the entity to delete; comparison is case-insensitive and the name is
     *                   normalized to uppercase.
     */
    fun deleteByEntity(entityName: String) = runBlockingMaybe { adeleteByEntity(entityName) }

    /**
     * Drop all namespaces and clear stored data for this PathRAG instance.
     */
    fun clear() = runBlockingMaybe { aclear() }

    /**
     * Drop all namespaces and clear stored data for this PathRAG instance.
     */
    suspend fun aclear() =
        indexMutex.withLock {
            fullDocs.drop()
            textChunks.drop()
            extracted.drop()
            chunkEntityRelationGraph.drop()
            entitiesVdb.drop()
            relationshipsVdb.drop()
            chunksVdb.drop()
            if (unifiedSpiEnabled) {
                clearUnifiedSpiState()
                pendingPublication = null
                capturePending = false
                unifiedSpiInitialized = true
            }
        }

    /**
     * Remove the named entity and all its relationships from the graph and associated vector stores.
     *
     * The provided `entityName` is normalized by trimming surrounding double quotes and uppercasing before deletion.
     *
     * @param entityName The entity identifier to delete (quotes will be trimmed; comparison is case-insensitive).
     */
    suspend fun adeleteByEntity(entityName: String) =
        indexMutex.withLock {
            capturePendingPublication()
            val key = entityName.trim('"').uppercase()
            entitiesVdb.deleteEntity(key)
            relationshipsVdb.deleteRelation(key)
            chunkEntityRelationGraph.deleteNode(key)
            if (unifiedSpiEnabled) publishUnifiedIndex()
            logger.info { "Entity '$key' and relationships deleted." }
        }

    /**
     * Remove the relationship between two entities from the graph and its associated vector entry.
     *
     * This call normalizes both identifiers to uppercase before deletion; it removes the relationship
     * record from the relationships vector store and deletes the corresponding edge from the graph.
     *
     * @param srcId Source entity identifier (will be normalized to uppercase).
     * @param tgtId Target entity identifier (will be normalized to uppercase).
     */
    fun deleteEdge(
        srcId: String,
        tgtId: String,
    ) = runBlockingMaybe { adeleteEdge(srcId, tgtId) }

    /**
     * Remove the relationship edge between two entities identified by source and target IDs.
     *
     * Source and target identifiers are normalized by trimming surrounding double quotes and converting to uppercase;
     * the relationship is removed from the relationships vector store and from the chunk-entity graph, and an informational
     * message is logged.
     *
     * @param srcId The source entity identifier (may include surrounding quotes).
     * @param tgtId The target entity identifier (may include surrounding quotes).
     */
    suspend fun adeleteEdge(
        srcId: String,
        tgtId: String,
    ) = indexMutex.withLock {
        capturePendingPublication()
        val srcKey = srcId.trim('"').uppercase()
        val tgtKey = tgtId.trim('"').uppercase()
        relationshipsVdb.deleteRelationBetween(srcKey, tgtKey)
        chunkEntityRelationGraph.deleteEdge(srcKey, tgtKey)
        if (unifiedSpiEnabled) publishUnifiedIndex()
        logger.info { "Edge '$srcKey' -> '$tgtKey' deleted." }
    }

    /**
     * Remove dangling edges and isolated nodes from the graph and corresponding vector stores.
     *
     * @return A map containing removal counts: `"removed_edges"` -> number of edges removed, `"removed_nodes"` -> number of nodes removed.
     */
    fun cleanupGraph(): Map<String, Int> = runBlockingMaybe { acleanupGraph() }

    /**
     * Remove edges that reference missing nodes and delete nodes with zero degree from the graph.
     *
     * @return A map with keys `removed_edges` and `removed_nodes` whose values are the counts of edges and nodes removed, respectively.
     */
    suspend fun acleanupGraph(): Map<String, Int> =
        indexMutex.withLock {
            capturePendingPublication()
            var removedEdges = 0
            var removedNodes = 0

            val nodeSet = chunkEntityRelationGraph.nodes().toSet()
            val danglingEdges = chunkEntityRelationGraph.edges().filter { (s, t) -> s !in nodeSet || t !in nodeSet }
            danglingEdges.forEach { (s, t) ->
                relationshipsVdb.deleteRelationBetween(s, t)
                chunkEntityRelationGraph.deleteEdge(s, t)
                removedEdges += 1
            }

            val nodes = chunkEntityRelationGraph.nodes()
            val isolated =
                nodes.filter { node ->
                    chunkEntityRelationGraph.nodeDegree(node) == 0
                }
            isolated.forEach { node ->
                entitiesVdb.deleteEntity(node)
                relationshipsVdb.deleteRelation(node)
                chunkEntityRelationGraph.deleteNode(node)
                removedNodes += 1
            }

            if (unifiedSpiEnabled) publishUnifiedIndex()
            logger.info { "Graph cleanup removed $removedEdges dangling edges and $removedNodes isolated nodes." }
            mapOf("removed_edges" to removedEdges, "removed_nodes" to removedNodes)
        }

    /**
     * Drop the graph and associated vector stores synchronously.
     */
    fun dropGraph() = runBlockingMaybe { adropGraph() }

    private suspend fun dropLocalGraph() {
        extracted.drop()
        chunkEntityRelationGraph.drop()
        entitiesVdb.drop()
        relationshipsVdb.drop()
    }

    /**
     * Remove the graph storage and its associated entity and relationship vector stores.
     *
     * Drops the chunk-entity-relationship graph and the entities and relationships vector databases, and logs an
     * informational message on completion. Reinsert the documents and any custom KG payloads to rebuild
     * the graph and replace legacy relationship vectors that lack endpoint metadata.
     */
    suspend fun adropGraph() =
        indexMutex.withLock {
            dropLocalGraph()
            if (unifiedSpiEnabled) publishUnifiedIndex()
            logger.info { "Graph and associated entity/relationship vectors dropped." }
        }

    override fun drop() = dropAll()

    /**
     * Drop all storage namespaces (graph, vectors, and KV stores).
     */
    fun dropAll() = runBlockingMaybe { adropAll() }

    /**
     * Remove all internal PathRAG storages.
     *
     * Attempts to drop each configured storage namespace (text chunks, full documents,
     * chunk-entity-relationship graph, entities vector, relationships vector, and chunks vector).
     * Failures for individual stores are logged and do not stop the method from attempting
     * to drop the remaining stores.
     */
    suspend fun adropAll() =
        indexMutex.withLock {
            runCatching { extracted.drop() }.onFailure { ex -> logger.warn(ex) { "Failed to drop extraction status" } }
            runCatching { textChunks.drop() }.onFailure { ex -> logger.warn(ex) { "Failed to drop textChunks KV" } }
            runCatching { fullDocs.drop() }.onFailure { ex -> logger.warn(ex) { "Failed to drop fullDocs KV" } }
            runCatching { chunkEntityRelationGraph.drop() }.onFailure { ex -> logger.warn(ex) { "Failed to drop graph storage" } }
            runCatching { entitiesVdb.drop() }.onFailure { ex -> logger.warn(ex) { "Failed to drop entities vector storage" } }
            runCatching { relationshipsVdb.drop() }.onFailure { ex -> logger.warn(ex) { "Failed to drop relationships vector storage" } }
            runCatching { chunksVdb.drop() }.onFailure { ex -> logger.warn(ex) { "Failed to drop chunks vector storage" } }
            if (unifiedSpiEnabled) {
                clearUnifiedSpiState()
                pendingPublication = null
                capturePending = false
                unifiedSpiInitialized = true
            }
            logger.info { "All PathRAG storages dropped." }
        }

    override suspend fun adrop() = adropAll()

    override fun inspectGraph(): Map<String, Any?> = runBlockingMaybe { ainspectGraph() }

    override suspend fun ainspectGraph(): Map<String, Any?> =
        indexMutex.withLock {
            if (unifiedSpiEnabled) {
                ensureUnifiedSpiIndexInitialized()
                inspectGraphFromUnifiedSpi()
            } else {
                buildGraphInspectionPayload()
            }
        }

    override fun saveGraph(path: String) = runBlockingMaybe { asaveGraph(path) }

    override suspend fun asaveGraph(path: String) = indexMutex.withLock { saveGraphSnapshot(path) }

    private suspend fun saveGraphSnapshot(path: String) {
        if (unifiedSpiEnabled) {
            saveUnifiedSpiCheckpoint(path)
            return
        }
        val payload =
            buildGraphInspectionPayload() +
                mapOf(
                    "version" to 2,
                    "chunks" to textChunks.checkpointRows(),
                    "documents" to fullDocs.checkpointRows(),
                    "extraction" to extracted.checkpointRows(),
                )
        writeStorageFileAtomically(File(path), objectMapper.writerWithDefaultPrettyPrinter().writeValueAsString(payload))
    }

    private suspend fun buildGraphInspectionPayload(): Map<String, Any?> {
        val nodeIds = chunkEntityRelationGraph.nodes()
        val edgePairs = chunkEntityRelationGraph.edges()
        val nodes =
            nodeIds.associateWith { nodeId ->
                chunkEntityRelationGraph.getNode(nodeId)?.toMap().orEmpty()
            }
        val edges =
            edgePairs.map { (source, target) ->
                mapOf(
                    "source" to source,
                    "target" to target,
                    "data" to chunkEntityRelationGraph.getEdge(source, target)?.toMap().orEmpty(),
                )
            }
        return mapOf(
            "nodes" to nodes,
            "edges" to edges,
            "metadata" to
                mapOf(
                    "nodeCount" to nodes.size,
                    "edgeCount" to edges.size,
                    "graphStorage" to graphStorage,
                    "workingDir" to workingDir,
                ),
        )
    }

    override fun loadGraph(path: String) = runBlockingMaybe { aloadGraph(path) }

    override suspend fun aloadGraph(path: String) = indexMutex.withLock { loadGraphSnapshot(path) }

    @Suppress("TooGenericExceptionCaught")
    private suspend fun loadGraphSnapshot(path: String) {
        if (unifiedSpiEnabled) {
            loadUnifiedSpiCheckpoint(path)
            return
        }
        val input = File(path)
        require(input.exists()) { "Graph snapshot file not found: $path" }
        val payloadType = object : TypeReference<Map<String, Any?>>() {}
        val payload =
            try {
                objectMapper.readValue(input, payloadType)
            } catch (e: Exception) {
                logger.error(e) { "Failed to parse graph snapshot from '$path'." }
                throw e
            }
        val checkpoint = parseGraphCheckpoint(payload)
        restoreLocalIndex(checkpoint.graph, checkpoint.corpus)
    }

    /**
     * Synchronously upserts an entity into the graph and entity vector stores.
     *
     * @param entityName The name of the entity; used as the entity key (normalized).
     * @param description Optional human-readable description for the entity.
     * @param entityType Optional entity type label; defaults to "UNKNOWN".
     * @param sourceId Optional source identifier to associate with the entity for provenance.
     */
    fun upsertEntity(
        entityName: String,
        description: String = "",
        entityType: String = "UNKNOWN",
        sourceId: String? = null,
    ) = runBlockingMaybe { aupsertEntity(entityName, description, entityType, sourceId) }

    /**
     * Upserts or creates an entity node in the graph and a corresponding vector entry in the entity vector store.
     *
     * @param entityName The name or identifier of the entity to upsert.
     * @param description A textual description stored as the entity's vector content.
     * @param entityType A category or type label for the entity (defaults to "UNKNOWN").
     * @param sourceId Optional provenance or source identifier associated with the entity.
     */
    suspend fun aupsertEntity(
        entityName: String,
        description: String = "",
        entityType: String = "UNKNOWN",
        sourceId: String? = null,
    ) = indexMutex.withLock {
        capturePendingPublication()
        val key = entityName.trim('"').uppercase()
        val nodeData =
            mapOf(
                "entity_type" to entityType,
                "description" to description,
                "source_id" to (sourceId ?: "UNKNOWN"),
                "entity_name" to key,
            )
        val vectorId = computeMdHashId(key, prefix = "ent-")
        runCatching { chunkEntityRelationGraph.upsertNode(key, nodeData) }
            .onFailure { ex -> logger.error(ex) { "Failed to upsert node $key" } }
        runCatching {
            entitiesVdb.upsert(mapOf(vectorId to entityVectorData(key, nodeData)))
        }.onFailure { ex -> logger.error(ex) { "Failed to upsert entity vector $vectorId" } }
        if (unifiedSpiEnabled) publishUnifiedIndex()
        logger.info { "Entity '$key' upserted." }
    }

    /**
     * Upsert an edge synchronously.
     */
    fun upsertEdge(
        srcId: String,
        tgtId: String,
        description: String = "",
        keywords: String = "",
        weight: Double = 1.0,
        sourceId: String? = null,
    ) = runBlockingMaybe { aupsertEdge(srcId, tgtId, description, keywords, weight, sourceId) }

    /**
     * Upserts an edge between two entities in the graph and creates or updates its corresponding relationship vector.
     *
     * The entity identifiers are normalized (trimmed of quoting and uppercased) before upsertion. The graph edge is
     * stored with metadata including `weight`, `description`, `keywords`, and `source_id`. A relationship vector entry
     * is created/updated with `src_id`, `tgt_id`, concatenated `content` (keywords, source, target, description), `keywords`,
     * `description`, and `source_id`.
     *
     * Failures during graph or vector upsertion are logged and do not propagate exceptions.
     *
     * @param srcId The source entity identifier.
     * @param tgtId The target entity identifier.
     * @param description Optional text describing the relationship.
     * @param keywords Optional keywords associated with the relationship.
     * @param weight Numeric weight for the relationship (default is 1.0).
     * @param sourceId Optional provenance identifier; when omitted a default placeholder is used in stored metadata.
     */
    suspend fun aupsertEdge(
        srcId: String,
        tgtId: String,
        description: String = "",
        keywords: String = "",
        weight: Double = 1.0,
        sourceId: String? = null,
    ) = indexMutex.withLock {
        capturePendingPublication()
        val srcKey = srcId.trim('"').uppercase()
        val tgtKey = tgtId.trim('"').uppercase()
        val data =
            mapOf(
                "weight" to weight,
                "description" to description,
                "keywords" to keywords,
                "source_id" to (sourceId ?: "UNKNOWN"),
            )
        runCatching { chunkEntityRelationGraph.upsertEdge(srcKey, tgtKey, data) }
            .onFailure { ex -> logger.error(ex) { "Failed to upsert edge $srcKey -> $tgtKey" } }
        val relId = relationshipVectorId(srcKey, tgtKey)
        runCatching {
            relationshipsVdb.upsert(mapOf(relId to relationshipVectorData(srcKey, tgtKey, data)))
        }.onFailure { ex -> logger.error(ex) { "Failed to upsert relationship vector $relId" } }
        if (unifiedSpiEnabled) publishUnifiedIndex()
        logger.info { "Edge '$srcKey' -> '$tgtKey' upserted." }
    }

    private data class UnifiedPublication(
        val nodes: List<GraphNodeRecord>,
        val edges: List<GraphEdgeRecord>,
        val corpus: CorpusCheckpoint,
    )

    private suspend fun publishUnifiedIndex() {
        capturePending = true
        flushPublication()
    }

    private suspend fun capturePendingPublication() {
        if (!capturePending) return
        pendingPublication = capturePublication()
        capturePending = false
    }

    private suspend fun flushPublication() {
        capturePendingPublication()
        val publication = pendingPublication ?: return
        writePublication(publication)
        unifiedSpiInitialized = true
        pendingPublication = null
    }

    private suspend fun ensureUnifiedSpiIndexInitialized() {
        if (!unifiedSpiEnabled) return
        flushPublication()
        if (unifiedSpiInitialized) return
        val session = unifiedSpiSession ?: return
        try {
            val graphSnapshot = session.graph(unifiedSpiGraphNamespace).snapshot()
            val chunkSnapshot = session.kv(unifiedSpiChunksNamespace).snapshot()
            val vectorSnapshot = session.vector(unifiedSpiVectorNamespace).snapshot()
            val hasSpiState =
                graphSnapshot.nodes.isNotEmpty() ||
                    graphSnapshot.edges.isNotEmpty() ||
                    chunkSnapshot.entries.isNotEmpty() ||
                    vectorSnapshot.records.isNotEmpty() ||
                    session.kv(unifiedSpiMetadataNamespace).get("updatedAt") != null
            if (hasSpiState) {
                hydrateLocalIndexFromUnifiedSpi(session)
                unifiedSpiInitialized = true
                return
            }

            val localHasState = chunkEntityRelationGraph.nodes().isNotEmpty() || textChunks.allKeys().isNotEmpty()
            if (localHasState) {
                syncUnifiedSpiFromLocal()
            }
            unifiedSpiInitialized = true
        } catch (ex: RuntimeException) {
            logger.warn(ex) { "PathRAG unified SPI state probe failed; leaving local storages active." }
            unifiedSpiInitialized = true
        }
    }

    private suspend fun saveUnifiedSpiCheckpoint(path: String) {
        val session = unifiedSpiSession ?: return
        val checkpointPath = "$path.unified_spi"
        ensureUnifiedSpiIndexInitialized()
        session.isolatedCheckpointSession().use { isolated ->
            copyCheckpointNamespaces(session, isolated)
            isolated.checkpoint(session.resolveCheckpointPath(checkpointPath).toString())
        }
    }

    private suspend fun loadUnifiedSpiCheckpoint(path: String) {
        val session = unifiedSpiSession ?: return
        val checkpointPath = "$path.unified_spi"
        session.isolatedCheckpointSession().use { isolated ->
            val root = session.resolveCheckpointPath(checkpointPath)
            val manifest =
                objectMapper.readValue(
                    root.resolve("manifest.json").toFile(),
                    PersistenceManifest::class.java,
                )
            require(manifest.graph.any { it.namespace == unifiedSpiGraphNamespace }) { "Missing PathRAG graph namespace" }
            isolated.restore(root.toString())
            hydrateLocalIndexFromUnifiedSpi(isolated)
            copyCheckpointNamespaces(isolated, session)
        }
        unifiedSpiInitialized = true
        pendingPublication = null
        capturePending = false
    }

    private fun copyCheckpointNamespaces(
        from: PersistenceSession,
        to: PersistenceSession,
    ) {
        to.graph(unifiedSpiGraphNamespace).restore(from.graph(unifiedSpiGraphNamespace).snapshot())
        to.vector(unifiedSpiVectorNamespace).restore(from.vector(unifiedSpiVectorNamespace).snapshot())
        for (namespace in listOf(
            unifiedSpiChunksNamespace,
            unifiedSpiDocumentsNamespace,
            unifiedSpiExtractionNamespace,
            unifiedSpiMetadataNamespace,
        )) {
            to.kv(namespace).restore(from.kv(namespace).snapshot())
        }
    }

    private fun clearUnifiedSpiState() {
        val session = unifiedSpiSession ?: return
        session.graph(unifiedSpiGraphNamespace).restore(GraphSnapshot())
        session.vector(unifiedSpiVectorNamespace).restore(VectorSnapshot(metric = "cosine"))
        session.kv(unifiedSpiDocumentsNamespace).restore(KvSnapshot())
        session.kv(unifiedSpiExtractionNamespace).restore(KvSnapshot())
        session.kv(unifiedSpiChunksNamespace).restore(KvSnapshot())
        session.kv(unifiedSpiMetadataNamespace).restore(KvSnapshot())
    }

    private suspend fun syncUnifiedSpiFromLocal() = writePublication(capturePublication())

    private suspend fun capturePublication(): UnifiedPublication {
        val nodeIds = chunkEntityRelationGraph.nodes()
        val edgePairs = chunkEntityRelationGraph.edges()
        val nodes =
            nodeIds.mapNotNull { nodeId ->
                val nodeData = chunkEntityRelationGraph.getNode(nodeId) ?: return@mapNotNull null
                GraphNodeRecord(id = nodeId, data = nodeData)
            }
        val edges =
            edgePairs.mapNotNull { (source, target) ->
                val edgeData = chunkEntityRelationGraph.getEdge(source, target) ?: return@mapNotNull null
                GraphEdgeRecord(source = source, target = target, data = edgeData)
            }

        fun chunkSources(data: Map<String, Any?>): List<String> =
            data["source_id"]
                ?.toString()
                .orEmpty()
                .split(pathrag.prompt.Prompts.GRAPH_FIELD_SEP, ",")
                .map(String::trim)
                .filter { it.startsWith("chunk-") }

        val graphSources = (nodes.flatMap { chunkSources(it.data) } + edges.flatMap { chunkSources(it.data) }).distinct()
        val incompleteSources = if (graphSources.isEmpty()) emptySet() else extracted.filterKeys(graphSources)
        val incompleteAttempts = incompleteSources.associateBy { "started-$it" }
        val missingAttempts = if (incompleteAttempts.isEmpty()) emptySet() else extracted.filterKeys(incompleteAttempts.keys.toList())
        val failedSources = incompleteAttempts.filterKeys { it !in missingAttempts }.values.toSet()

        fun hasCommittedSources(data: Map<String, Any?>): Boolean = chunkSources(data).none { it in failedSources }

        val committedNodes = nodes.filter { hasCommittedSources(it.data) }
        val committedIds = committedNodes.map { it.id }.toSet()
        val committedEdges = edges.filter { it.source in committedIds && it.target in committedIds && hasCommittedSources(it.data) }
        return UnifiedPublication(
            committedNodes,
            committedEdges,
            CorpusCheckpoint(textChunks.checkpointRows(), fullDocs.checkpointRows(), extracted.checkpointRows()),
        )
    }

    private suspend fun writePublication(publication: UnifiedPublication) {
        val session = unifiedSpiSession ?: return
        val (nodes, edges, corpus) = publication
        val chunkRecords = corpus.chunks
        val vectorRecords = buildUnifiedSpiVectorRecords(nodes, edges, chunkRecords)
        session.graph(unifiedSpiGraphNamespace).restore(
            GraphSnapshot(
                nodes = nodes,
                edges = edges,
                metadata =
                    mapOf(
                        "nodeCount" to nodes.size,
                        "edgeCount" to edges.size,
                        "graphStorage" to graphStorage,
                    ),
            ),
        )

        session.kv(unifiedSpiChunksNamespace).restore(
            KvSnapshot(
                entries = chunkRecords,
                metadata = mapOf("chunkCount" to chunkRecords.size),
            ),
        )

        session.kv(unifiedSpiDocumentsNamespace).restore(KvSnapshot(corpus.documents))
        session.kv(unifiedSpiExtractionNamespace).restore(KvSnapshot(corpus.extraction))
        val dimensions = vectorRecords.firstOrNull()?.vector?.size
        session.vector(unifiedSpiVectorNamespace, dimensions = dimensions, metric = "cosine").restore(
            VectorSnapshot(
                dimensions = dimensions,
                metric = "cosine",
                records = vectorRecords,
                metadata = mapOf("recordCount" to vectorRecords.size),
            ),
        )

        session.kv(unifiedSpiMetadataNamespace).putAll(
            mapOf(
                "updatedAt" to Instant.now().toString(),
                "recordCount" to vectorRecords.size,
                "chunkCount" to chunkRecords.size,
                "nodeCount" to nodes.size,
                "edgeCount" to edges.size,
            ),
        )
    }

    private suspend fun buildUnifiedSpiVectorRecords(
        nodes: List<GraphNodeRecord>,
        edges: List<GraphEdgeRecord>,
        chunks: Map<String, Map<String, Any>>,
    ): List<VectorRecord> {
        val records = mutableListOf<VectorRecord>()

        val entityRows = nodes.map { entityVectorData(it.id, it.data) }
        val entityVectors = if (entityRows.isEmpty()) emptyList() else embeddingFunc(entityRows.map { it.getValue("content") })
        nodes.forEachIndexed { index, node ->
            records += VectorRecord("entity:${node.id}", entityVectors[index].toList(), entityRows[index] + ("kind" to "entity"))
        }

        val relationRows = edges.map { relationshipVectorData(it.source, it.target, it.data) }
        val relationVectors = if (relationRows.isEmpty()) emptyList() else embeddingFunc(relationRows.map { it.getValue("content") })
        edges.forEachIndexed { index, edge ->
            records +=
                VectorRecord(
                    relationshipVectorId(edge.source, edge.target),
                    relationVectors[index].toList(),
                    relationRows[index] + ("kind" to "relation"),
                )
        }

        val chunkEntries = chunks.entries.filter { !it.value["content"]?.toString().isNullOrBlank() }
        val chunkContents = chunkEntries.map { (_, payload) -> payload["content"]?.toString().orEmpty().trim() }
        val chunkVectors = if (chunkContents.isEmpty()) emptyList() else embeddingFunc(chunkContents)
        chunkEntries.forEachIndexed { index, (chunkId, payload) ->
            val content = chunkContents[index]
            val vector = chunkVectors[index].toList()
            records +=
                VectorRecord(
                    id = "chunk:$chunkId",
                    vector = vector,
                    metadata =
                        mapOf(
                            "kind" to "chunk",
                            "chunk_id" to chunkId,
                            "content" to content,
                            "full_doc_id" to (payload["full_doc_id"]?.toString().orEmpty()),
                            "source_id" to (payload["source_id"]?.toString().orEmpty()),
                        ),
                )
        }

        check(records.all { it.vector.isNotEmpty() && it.vector.all(Double::isFinite) }) {
            "Invalid PathRAG vectors for publication"
        }
        return records
    }

    private suspend fun hydrateLocalIndexFromUnifiedSpi(session: PersistenceSession) {
        val graphSnapshot = session.graph(unifiedSpiGraphNamespace).snapshot()
        val corpus =
            CorpusCheckpoint(
                checkpointRows(session.kv(unifiedSpiChunksNamespace).snapshot().entries),
                checkpointRows(session.kv(unifiedSpiDocumentsNamespace).snapshot().entries),
                checkpointRows(session.kv(unifiedSpiExtractionNamespace).snapshot().entries),
            )
        restoreLocalIndex(graphSnapshot, corpus)
    }

    private suspend fun restoreLocalIndex(
        graphSnapshot: GraphSnapshot,
        corpus: CorpusCheckpoint?,
    ) {
        val entityRows =
            graphSnapshot.nodes.associate { node -> computeMdHashId(node.id, prefix = "ent-") to entityVectorData(node.id, node.data) }
        val relationshipRows =
            graphSnapshot.edges.associate { edge ->
                relationshipVectorId(edge.source, edge.target) to relationshipVectorData(edge.source, edge.target, edge.data)
            }

        suspend fun rebuildVectors(
            current: BaseVectorStorage,
            rows: Map<String, Map<String, Any?>>,
        ): BaseVectorStorage {
            val target = if (current is NanoVectorDBStorage) createVectorStorage(current.namespace) else current.also { it.drop() }
            target.upsert(rows)
            return target
        }

        val newEntities = rebuildVectors(entitiesVdb, entityRows)
        val newRelationships = rebuildVectors(relationshipsVdb, relationshipRows)
        val newChunks = corpus?.let { rebuildVectors(chunksVdb, it.chunks) } ?: chunksVdb
        extracted.drop()
        chunkEntityRelationGraph.drop()
        graphSnapshot.nodes.forEach { node -> chunkEntityRelationGraph.upsertNode(node.id, node.data) }
        graphSnapshot.edges.forEach { edge -> chunkEntityRelationGraph.upsertEdge(edge.source, edge.target, edge.data) }
        if (corpus != null) {
            textChunks.drop()
            fullDocs.drop()
            textChunks.upsert(corpus.chunks)
            fullDocs.upsert(corpus.documents)
        }
        entitiesVdb = newEntities
        relationshipsVdb = newRelationships
        chunksVdb = newChunks
        if (corpus != null) extracted.upsert(corpus.extraction)
    }

    private fun inspectGraphFromUnifiedSpi(): Map<String, Any?> {
        val session = unifiedSpiSession ?: return emptyMap()
        val snapshot = session.graph(unifiedSpiGraphNamespace).snapshot()
        val nodes =
            snapshot.nodes.associate { node ->
                node.id to node.data
            }
        val edges =
            snapshot.edges.map { edge ->
                mapOf(
                    "source" to edge.source,
                    "target" to edge.target,
                    "data" to edge.data,
                )
            }
        return mapOf(
            "nodes" to nodes,
            "edges" to edges,
            "metadata" to
                mapOf(
                    "nodeCount" to nodes.size,
                    "edgeCount" to edges.size,
                    "graphStorage" to graphStorage,
                    "workingDir" to workingDir,
                    "persistenceBackend" to session.backendId,
                ),
        )
    }

    private suspend fun retrieveContextFromUnifiedSpi(
        query: String,
        param: QueryParam,
    ): String {
        val session = unifiedSpiSession ?: return ""
        val (snapshot, vectors, chunks) =
            indexMutex.withLock {
                ensureUnifiedSpiIndexInitialized()
                val graph = session.graph(unifiedSpiGraphNamespace).snapshot()
                val sources = session.kv(unifiedSpiChunksNamespace).snapshot()
                if (graph.nodes.isEmpty() && graph.edges.isEmpty()) {
                    return retrieveUngraphedContext(query, param, session, sources)
                }
                Triple(graph, session.vector(unifiedSpiVectorNamespace).snapshot().records, sources)
            }
        val graph = NetworkXStorage("query", emptyMap(), null)
        for (node in snapshot.nodes) graph.upsertNode(node.id, node.data)
        for (edge in snapshot.edges) graph.upsertEdge(edge.source, edge.target, edge.data)
        val (low, high) = extractKeywords(llmModelFunc, query, globalConfig())
        val embeddings = mutableMapOf<String, DoubleArray>()

        suspend fun hits(
            kind: String,
            keywords: String,
        ): List<Map<String, Any?>> {
            if (keywords.isBlank()) return emptyList()
            val candidates = vectors.filter { it.metadata["kind"] == kind }
            if (candidates.isEmpty()) return emptyList()
            val embedding = embeddings.getOrPut(keywords) { embeddingFunc(listOf(keywords)).first() }
            return candidates
                .filter { it.vector.size == embedding.size }
                .map { cosineSimilarity(embedding, it.vector.toDoubleArray()) to it.metadata }
                .sortedByDescending { it.first }
                .take(param.topK.coerceAtLeast(1))
                .map { it.second }
        }
        return renderGraphContext(param, graph, { hits("entity", low) }, { hits("relation", high) }) { ids ->
            ids.map { id -> (chunks.entries[id] as? Map<*, *>)?.get("content")?.let { mapOf("content" to it) } }
        }
    }

    private suspend fun retrieveUngraphedContext(
        query: String,
        param: QueryParam,
        session: PersistenceSession,
        chunkSnapshot: KvSnapshot,
    ): String {
        val topK = param.topK.coerceAtLeast(1)
        val lexicalCandidates =
            chunkSnapshot.entries.values
                .mapNotNull { value ->
                    val row = value as? Map<*, *> ?: return@mapNotNull null
                    row["content"]?.toString()?.trim()?.takeIf { it.isNotBlank() }
                }
        val selected =
            if (lexicalCandidates.isNotEmpty()) {
                lexicalCandidates
                    .map { candidate -> candidate to lexicalMatchScore(query, candidate) }
                    .sortedByDescending { it.second }
                    .take(topK)
                    .map { it.first }
            } else {
                val queryEmbedding = embedTexts(listOf(query)).firstOrNull()?.toList() ?: return ""
                try {
                    session
                        .vector(unifiedSpiVectorNamespace, dimensions = queryEmbedding.size, metric = "cosine")
                        .query(queryEmbedding, topK = topK)
                        .mapNotNull { record ->
                            record.metadata["content"]
                                ?.toString()
                                ?.trim()
                                ?.takeIf { it.isNotBlank() }
                        }
                } catch (ex: RuntimeException) {
                    logger.warn(ex) { "Unified SPI vector retrieval failed for PathRAG." }
                    emptyList()
                }
            }
        return truncateTextByTokenSize(
            selected.joinToString("\n\n"),
            minOf(
                param.maxTokenForTextUnit,
                param.maxContextTokens ?: Int.MAX_VALUE,
            ),
        )
    }

    private suspend fun embedTexts(texts: List<String>): List<DoubleArray> {
        val valid = texts.map { it.trim() }.filter { it.isNotBlank() }
        if (valid.isEmpty()) return emptyList()
        return try {
            embeddingFunc(valid)
        } catch (ex: RuntimeException) {
            logger.warn(ex) { "Failed to compute embeddings for PathRAG unified SPI sync." }
            emptyList()
        }
    }

    private fun lexicalMatchScore(
        query: String,
        candidate: String,
    ): Double {
        val queryTokens = wordRegex.findAll(query.lowercase()).map { it.value }.toSet()
        if (queryTokens.isEmpty()) return 0.0
        val candidateTokens = wordRegex.findAll(candidate.lowercase()).map { it.value }.toSet()
        if (candidateTokens.isEmpty()) return 0.0
        return queryTokens.intersect(candidateTokens).size.toDouble() / queryTokens.size.toDouble()
    }

    /**
     * Releases resources used by PathRAG by closing any underlying storage components.
     *
     * Closes the configured storage components (fullDocs, extraction status, textChunks, chunkEntityRelationGraph,
     * entitiesVdb, relationshipsVdb, chunksVdb) when they implement `AutoCloseable`.
     */
    override fun close() {
        listOf(
            fullDocs,
            extracted,
            textChunks,
            chunkEntityRelationGraph,
            entitiesVdb,
            relationshipsVdb,
            chunksVdb,
        ).forEach { (it as? AutoCloseable)?.close() }
    }
}
