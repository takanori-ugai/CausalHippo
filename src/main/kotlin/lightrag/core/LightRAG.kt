package lightrag.core

import dev.langchain4j.model.embedding.EmbeddingModel
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import lightrag.operate.generateReferenceListFromChunks
import lightrag.operate.rankAndLimitChunks
import lightrag.operate.relationKey
import lightrag.services.IngestionService
import lightrag.services.LightIndexCheckpoint
import lightrag.services.QueryService
import lightrag.services.StorageManager
import lightrag.services.replaceRows
import lightrag.services.saveSpiCheckpoint
import lightrag.services.snapshotRows
import lightrag.utils.computeMd5
import lightrag.utils.writeStorageFileAtomically
import shared.rag.CommonRag
import shared.rag.spi.persistence.GraphEdgeRecord
import shared.rag.spi.persistence.GraphNodeRecord
import shared.rag.spi.persistence.GraphSnapshot
import shared.rag.spi.persistence.KvSnapshot
import shared.rag.spi.persistence.PersistenceSession
import shared.rag.spi.persistence.VectorRecord
import shared.rag.spi.persistence.VectorSnapshot
import tools.jackson.core.type.TypeReference
import tools.jackson.module.kotlin.jacksonObjectMapper
import java.io.File
import java.nio.file.Files
import java.time.Instant

private val logger =
    io.github.oshai.kotlinlogging.KotlinLogging
        .logger {}
private val wordRegex = Regex("\\w+")

/**
 * Parameters for a query.
 * @property mode The query mode.
 * @property onlyNeedContext Whether to return only the context.
 * @property onlyNeedPrompt Whether to return only the prompt.
 * @property responseType The desired response type.
 * @property stream Whether to stream the response.
 * @property topK The number of top results to return.
 * @property chunkTopK The number of top chunks to return.
 * @property maxEntityTokens The maximum number of tokens for entities.
 * @property maxRelationTokens The maximum number of tokens for relations.
 * @property maxTotalTokens The maximum total number of tokens.
 * @property hlKeywords Keywords to highlight.
 * @property llKeywords Keywords to lowlight.
 * @property conversationHistory The conversation history.
 * @property userPrompt The user prompt.
 * @property enableRerank Whether to enable reranking.
 * @property includeReferences Whether to include references.
 */
@Serializable
data class QueryParam(
    val mode: String = "global",
    @SerialName("only_need_context")
    val onlyNeedContext: Boolean = false,
    @SerialName("only_need_prompt")
    val onlyNeedPrompt: Boolean = false,
    @SerialName("response_type")
    val responseType: String? = "Multiple Paragraphs",
    val stream: Boolean = false,
    @SerialName("top_k")
    val topK: Int = 40,
    @SerialName("chunk_top_k")
    val chunkTopK: Int = 20,
    @SerialName("max_entity_tokens")
    val maxEntityTokens: Int = 6000,
    @SerialName("max_relation_tokens")
    val maxRelationTokens: Int = 8000,
    @SerialName("max_total_tokens")
    val maxTotalTokens: Int = 30000,
    @SerialName("hl_keywords")
    var hlKeywords: List<String> = emptyList(),
    @SerialName("ll_keywords")
    var llKeywords: List<String> = emptyList(),
    @SerialName("conversation_history")
    val conversationHistory: List<Map<String, String>> = emptyList(),
    @SerialName("user_prompt")
    val userPrompt: String? = null,
    @SerialName("enable_rerank")
    val enableRerank: Boolean = true,
    @SerialName("include_references")
    val includeReferences: Boolean = false,
)

class LightRAG(
    private val ingestionService: IngestionService,
    private val queryService: QueryService,
    val storageManager: StorageManager,
    private val embeddingModelForSpi: EmbeddingModel? = null,
    private val persistenceSession: PersistenceSession? = null,
    private val useUnifiedSpiForRetrievalAndIndex: Boolean = false,
    private val persistenceNamespacePrefix: String = "lightrag",
) : CommonRag<QueryParam, QueryResult?> {
    private val objectMapper = jacksonObjectMapper()
    private val indexMutex = Mutex()

    private val unifiedSpiSession = persistenceSession
    private val unifiedSpiEnabled = useUnifiedSpiForRetrievalAndIndex && unifiedSpiSession != null
    private val unifiedSpiNamespacePrefix = persistenceNamespacePrefix.trim().ifEmpty { "lightrag" }
    private val unifiedSpiGraphNamespace = "${unifiedSpiNamespacePrefix}_graph"
    private val unifiedSpiVectorNamespace = "${unifiedSpiNamespacePrefix}_vector"
    private val unifiedSpiChunksNamespace = "${unifiedSpiNamespacePrefix}_chunks"
    private val unifiedSpiDocumentsNamespace = "${unifiedSpiNamespacePrefix}_documents"
    private val unifiedSpiStatusesNamespace = "${unifiedSpiNamespacePrefix}_statuses"
    private val unifiedSpiMetadataNamespace = "${unifiedSpiNamespacePrefix}_metadata"
    private var unifiedSpiInitialized = false
    private var unifiedSpiPublicationPending = false

    private data class PublishedIndex(
        val graph: GraphSnapshot,
        val chunks: KvSnapshot,
        val vectors: VectorSnapshot,
    )

    private var publishedReadView: Pair<PublishedIndex, StorageManager>? = null
    private var importedGraphWithoutChunkProvenance = false

    init {
        if (unifiedSpiEnabled) {
            runBlocking { ensureUnifiedSpiIndexInitializedInternal() }
        }
    }

    /**
     * Inserts a single document.
     * @param input The document to insert.
     * @param fileSource The source of the file.
     * @return A track ID for the insertion.
     */
    suspend fun insert(
        input: String,
        fileSource: String? = null,
    ): String =
        indexMutex.withLock {
            ingestionService.insert(input, fileSource).also { publishUnifiedIndex() }
        }

    /**
     * Inserts multiple documents.
     * @param input The documents to insert.
     * @param fileSources The sources of the files.
     * @return A track ID for the insertion.
     */
    suspend fun insert(
        input: List<String>,
        fileSources: List<String>? = null,
    ): String =
        indexMutex.withLock {
            ingestionService.insert(input, fileSources).also { publishUnifiedIndex() }
        }

    override fun upsert(data: String) = runBlocking { aupsert(data) }

    override fun upsert(data: Collection<String>) = runBlocking { aupsert(data) }

    override suspend fun aupsert(data: String) {
        val doc = data.trim()
        if (doc.isBlank()) {
            logger.warn { "No valid String documents found in upsert payload." }
            return
        }
        insert(doc)
    }

    override suspend fun aupsert(data: Collection<String>) {
        val docs =
            data
                .map { it.trim() }
                .filter { it.isNotBlank() }
        if (docs.isEmpty()) {
            logger.warn { "No valid String documents found in upsert payload." }
            return
        }
        insert(docs)
    }

    /**
     * Rebuilds the derived storage if it is empty.
     */
    suspend fun rebuildDerivedStorageIfEmpty() =
        indexMutex.withLock {
            ingestionService.rebuildDerivedStorageIfEmpty()
            publishUnifiedIndex()
        }

    private suspend fun publishUnifiedIndex() {
        if (unifiedSpiEnabled) {
            unifiedSpiPublicationPending = true
            syncUnifiedSpiFromLocal()
            unifiedSpiInitialized = true
            unifiedSpiPublicationPending = false
        }
    }

    /**
     * Queries the LightRAG system.
     * @param query The query to execute.
     * @param param The query parameters.
     * @return The query result.
     */
    override fun query(
        query: String,
        param: QueryParam,
    ): QueryResult? = runBlocking { aquery(query, param) }

    override suspend fun aquery(
        query: String,
        param: QueryParam,
    ): QueryResult? =
        indexMutex.withLock {
            if (unifiedSpiEnabled && param.mode in setOf("local", "global", "hybrid", "mix", "naive")) {
                ensureUnifiedSpiIndexInitializedInternal()
                val session = checkNotNull(unifiedSpiSession)
                val graph = session.graph(unifiedSpiGraphNamespace).snapshot()
                if (param.mode != "naive" && (!param.onlyNeedContext || graph.nodes.isNotEmpty() || graph.edges.isNotEmpty())) {
                    val index =
                        PublishedIndex(
                            graph,
                            session.kv(unifiedSpiChunksNamespace).snapshot(),
                            session.vector(unifiedSpiVectorNamespace).snapshot(),
                        )
                    val stores =
                        publishedReadView?.takeIf { it.first == index }?.second ?: run {
                            val view =
                                StorageManager(
                                    ".",
                                    storageManager.chunksVdb.embeddingFunc,
                                    addonConfig = AddonConfig(cosineBetterThreshold = storageManager.entitiesVdb.cosineBetterThanThreshold),
                                    globalConfig = storageManager.chunksVdb.globalConfig,
                                )
                            populatePublishedIndex(view, index.graph, index.chunks, index.vectors)
                            publishedReadView = index to view
                            view
                        }
                    return@withLock queryService.queryPublishedGraph(stores, query, param)
                }
                if (param.onlyNeedContext && (param.mode == "naive" || (graph.nodes.isEmpty() && graph.edges.isEmpty()))) {
                    val candidates = retrieveContextFromUnifiedSpi(query, maxOf(param.topK, param.chunkTopK, 1))
                    val retained =
                        rankAndLimitChunks(
                            query,
                            candidates,
                            param.copy(chunkTopK = param.chunkTopK.coerceAtLeast(1)),
                            storageManager.chunksVdb.globalConfig,
                            param.maxTotalTokens,
                        )
                    val (references, chunks) = generateReferenceListFromChunks(retained)
                    val texts = chunks.map { it.getValue("content").toString() }
                    return@withLock QueryResult(
                        content = texts.joinToString(separator = "\n\n"),
                        rawData = mapOf("data" to mapOf("context" to texts, "chunks" to chunks, "references" to references)),
                    )
                }
            }
            queryService.query(query, param)
        }

    override fun drop() = runBlocking { adrop() }

    override suspend fun adrop() {
        dropStorage()
    }

    internal suspend fun dropStorage(): Map<String, Map<String, String>> =
        indexMutex.withLock {
            storageManager.drop().also {
                importedGraphWithoutChunkProvenance = false
                if (unifiedSpiEnabled) {
                    clearUnifiedSpiState()
                    unifiedSpiInitialized = true
                    unifiedSpiPublicationPending = false
                }
            }
        }

    override fun inspectGraph(): Map<String, Any?> = runBlocking { ainspectGraph() }

    override suspend fun ainspectGraph(): Map<String, Any?> =
        indexMutex.withLock {
            if (unifiedSpiEnabled) {
                ensureUnifiedSpiIndexInitializedInternal()
                inspectGraphFromUnifiedSpi()
            } else {
                inspectGraphFromLocal()
            }
        }

    override fun saveGraph(path: String) = runBlocking { asaveGraph(path) }

    @Suppress("TooGenericExceptionCaught")
    override suspend fun asaveGraph(path: String) =
        indexMutex.withLock {
            require(path.isNotBlank()) { "path must not be blank" }
            if (unifiedSpiEnabled) saveUnifiedSpiCheckpoint(path) else saveLocalSnapshot(path)
        }

    override fun loadGraph(path: String) = runBlocking { aloadGraph(path) }

    @Suppress("TooGenericExceptionCaught", "UNCHECKED_CAST")
    override suspend fun aloadGraph(path: String) =
        indexMutex.withLock {
            require(path.isNotBlank()) { "path must not be blank" }
            if (unifiedSpiEnabled) {
                loadUnifiedSpiCheckpoint(path)
            } else {
                loadLocalSnapshot(path)
            }
        }

    /**
     * Gets the processing status of the documents.
     * @return A map of the status counts.
     */
    suspend fun getProcessingStatus(): Map<String, Int> = ingestionService.getProcessingStatus()

    /**
     * Deletes a document by its ID.
     * @param docId The ID of the document to delete.
     * @return A map of the status.
     */
    suspend fun deleteByDocId(docId: String): Map<String, String> =
        indexMutex.withLock {
            check(!importedGraphWithoutChunkProvenance) { "Cannot delete documents from an imported graph without chunk provenance" }
            ingestionService.deleteByDocId(docId).also { result ->
                if (result["status"] == "success" || unifiedSpiPublicationPending) publishUnifiedIndex()
            }
        }

    private suspend fun saveLocalSnapshot(path: String) {
        val snapshot = LightIndexCheckpoint.capture(storageManager, importedGraphWithoutChunkProvenance)
        writeStorageFileAtomically(File(path), objectMapper.writerWithDefaultPrettyPrinter().writeValueAsString(snapshot))
    }

    @Suppress("UNCHECKED_CAST")
    private suspend fun loadLocalSnapshot(path: String) {
        val input = File(path)
        require(input.exists()) { "Graph snapshot file not found: $path" }

        val payloadType = object : TypeReference<Map<String, Any?>>() {}
        val payload =
            try {
                objectMapper.readValue(input, payloadType)
            } catch (e: Exception) {
                logger.error(e) { "Failed to parse LightRAG graph snapshot from '$path'." }
                throw e
            }

        val version = payload["formatVersion"]
        val checkpoint =
            if ("formatVersion" in payload) {
                require(version == 2) { "Unsupported LightRAG checkpoint version: $version" }
                objectMapper.convertValue(payload, LightIndexCheckpoint::class.java)
            } else {
                null
            }
        require(payload["nodes"] is List<*> && payload["edges"] is List<*>) { "Expected nodes and edges in LightRAG snapshot" }
        val previous = LightIndexCheckpoint.capture(storageManager, importedGraphWithoutChunkProvenance)
        try {
            if (checkpoint != null) {
                checkpoint.restore(storageManager)
                importedGraphWithoutChunkProvenance = checkpoint.graphOnly
            } else {
                restoreLegacyGraph(payload["nodes"] as List<*>, payload["edges"] as List<*>)
                replaceRows(storageManager.fullDocs, emptyMap())
                replaceRows(storageManager.docStatusStorage, emptyMap())
                storageManager.persist()
            }
        } catch (ex: Exception) {
            withContext(NonCancellable) {
                runCatching { previous.restore(storageManager) }.exceptionOrNull()?.let(ex::addSuppressed)
                importedGraphWithoutChunkProvenance = previous.graphOnly
            }
            throw ex
        }
    }

    private suspend fun restoreLegacyGraph(
        nodesRaw: List<*>,
        edgesRaw: List<*>,
    ) {
        resetLocalDerivedState()
        importedGraphWithoutChunkProvenance = nodesRaw.isNotEmpty() || edgesRaw.isNotEmpty()

        nodesRaw.forEach { rawNode ->
            val nodeMap = asStringMap(rawNode)
            val nodeId = requireNotNull(nodeIdentifier(nodeMap)) { "Missing snapshot node identifier" }
            val nodeData = nodeStorageData(nodeMap, nodeId)

            storageManager.chunkEntityRelationGraph.upsertNode(nodeId, nodeData)
            storageManager.fullEntities.upsert(mapOf(nodeId to nodeData.mapValues { it.value as Any }))

            val entityDescription = nodeData["description"].orEmpty()
            val entityVdbData =
                mapOf(
                    computeMd5(nodeId) to
                        mapOf(
                            "content" to "$nodeId\n$entityDescription",
                            "entity_name" to nodeId,
                        ),
                )
            storageManager.entitiesVdb.upsert(entityVdbData)
        }

        edgesRaw.forEach { rawEdge ->
            val edgeMap = asStringMap(rawEdge)
            val source = requireNotNull(edgeSource(edgeMap)) { "Missing snapshot edge source" }
            val target = requireNotNull(edgeTarget(edgeMap)) { "Missing snapshot edge target" }
            val edgeData = edgeStorageData(edgeMap, source, target)

            storageManager.chunkEntityRelationGraph.upsertEdge(source, target, edgeData)

            val edgeKey = relationKey(source, target)
            storageManager.fullRelations.upsert(mapOf(edgeKey to edgeData.mapValues { it.value as Any }))
            val relContent =
                "${edgeData["keywords"].orEmpty()}\t$source\n$target\n${edgeData["description"].orEmpty()}"
            storageManager.relationshipsVdb.upsert(
                mapOf(
                    computeMd5(edgeKey) to
                        mapOf(
                            "content" to relContent,
                            "src_id" to source,
                            "tgt_id" to target,
                        ),
                ),
            )
        }
    }

    private suspend fun saveUnifiedSpiCheckpoint(path: String) {
        val session = unifiedSpiSession ?: return
        ensureUnifiedSpiIndexInitializedInternal()
        saveSpiCheckpoint(session, path)
        session.kv(unifiedSpiMetadataNamespace).put("lastCheckpointPath", path)
    }

    private suspend fun loadUnifiedSpiCheckpoint(path: String) {
        val session = unifiedSpiSession ?: return
        val previous = LightIndexCheckpoint.capture(storageManager, importedGraphWithoutChunkProvenance)
        val backup = Files.createTempDirectory("lightrag-restore-")
        try {
            session.checkpoint(backup.toString())
            try {
                session.restore(path)
                hydrateLocalIndexFromUnifiedSpi()
                unifiedSpiInitialized = true
                unifiedSpiPublicationPending = false
                publishedReadView = null
            } catch (ex: Exception) {
                withContext(NonCancellable) {
                    runCatching { session.restore(backup.toString()) }.exceptionOrNull()?.let(ex::addSuppressed)
                    runCatching { previous.restore(storageManager) }.exceptionOrNull()?.let(ex::addSuppressed)
                    importedGraphWithoutChunkProvenance = previous.graphOnly
                }
                throw ex
            }
        } finally {
            backup.toFile().deleteRecursively()
        }
    }

    private suspend fun ensureUnifiedSpiIndexInitializedInternal() {
        if (!unifiedSpiEnabled) return
        if (unifiedSpiPublicationPending) publishUnifiedIndex()
        if (unifiedSpiInitialized) return
        val session = unifiedSpiSession ?: return
        val graphSnapshot = session.graph(unifiedSpiGraphNamespace).snapshot()
        val chunksSnapshot = session.kv(unifiedSpiChunksNamespace).snapshot()
        val vectorSnapshot = session.vector(unifiedSpiVectorNamespace).snapshot()
        val hasSpiState =
            graphSnapshot.nodes.isNotEmpty() ||
                graphSnapshot.edges.isNotEmpty() ||
                chunksSnapshot.entries.isNotEmpty() ||
                vectorSnapshot.records.isNotEmpty() || session.kv(unifiedSpiMetadataNamespace).get("updatedAt") != null
        if (hasSpiState) {
            hydrateLocalIndexFromUnifiedSpi()
            unifiedSpiInitialized = true
            return
        }

        val localHasGraph = storageManager.chunkEntityRelationGraph.getAllNodes().isNotEmpty()
        val localHasChunks = !storageManager.textChunks.isEmpty()
        if (localHasGraph || localHasChunks || !storageManager.fullDocs.isEmpty() || !storageManager.docStatusStorage.isEmpty()) {
            syncUnifiedSpiFromLocal()
        }
        unifiedSpiInitialized = true
    }

    private fun clearUnifiedSpiState() {
        publishedReadView = null
        val session = unifiedSpiSession ?: return
        session.graph(unifiedSpiGraphNamespace).restore(GraphSnapshot())
        session.vector(unifiedSpiVectorNamespace).restore(VectorSnapshot(metric = "cosine"))
        session.kv(unifiedSpiChunksNamespace).restore(KvSnapshot())
        session.kv(unifiedSpiMetadataNamespace).restore(KvSnapshot())
        session.kv(unifiedSpiDocumentsNamespace).restore(KvSnapshot())
        session.kv(unifiedSpiStatusesNamespace).restore(KvSnapshot())
    }

    private suspend fun syncUnifiedSpiFromLocal() {
        val session = unifiedSpiSession ?: return

        val localNodes = storageManager.chunkEntityRelationGraph.getAllNodes()
        val localEdges = storageManager.chunkEntityRelationGraph.getAllEdges()

        val graphNodes =
            localNodes.mapNotNull { raw ->
                val row = asStringMap(raw)
                val id = nodeIdentifier(row) ?: return@mapNotNull null
                GraphNodeRecord(id = id, data = row + mapOf("entity_id" to id))
            }
        val graphEdges =
            localEdges.mapNotNull { raw ->
                val row = asStringMap(raw)
                val source = edgeSource(row) ?: return@mapNotNull null
                val target = edgeTarget(row) ?: return@mapNotNull null
                GraphEdgeRecord(
                    source = source,
                    target = target,
                    data =
                        row +
                            mapOf(
                                "src_id" to source,
                                "tgt_id" to target,
                            ),
                )
            }

        session.graph(unifiedSpiGraphNamespace).restore(
            GraphSnapshot(
                nodes = graphNodes,
                edges = graphEdges,
                metadata =
                    mapOf(
                        "nodeCount" to graphNodes.size,
                        "edgeCount" to graphEdges.size,
                    ),
            ),
        )

        val chunkIds = storageManager.textChunks.keys().orEmpty() + collectChunkIds(graphNodes, graphEdges)
        val chunkEntries =
            buildMap<String, Any?> {
                for (chunkId in chunkIds) {
                    val chunk = storageManager.textChunks.getById(chunkId) ?: continue
                    put(chunkId, chunk)
                }
            }
        session.kv(unifiedSpiChunksNamespace).restore(
            KvSnapshot(
                entries = chunkEntries,
                metadata = mapOf("chunkCount" to chunkEntries.size),
            ),
        )

        val vectorRecords = buildUnifiedSpiVectorRecords(graphNodes, graphEdges, chunkEntries)
        val dimensions = vectorRecords.firstOrNull()?.vector?.size
        session
            .vector(unifiedSpiVectorNamespace, dimensions = dimensions, metric = "cosine")
            .restore(
                VectorSnapshot(
                    dimensions = dimensions,
                    metric = "cosine",
                    records = vectorRecords,
                    metadata = mapOf("recordCount" to vectorRecords.size),
                ),
            )

        session.kv(unifiedSpiDocumentsNamespace).restore(KvSnapshot(snapshotRows(storageManager.fullDocs)))
        session.kv(unifiedSpiStatusesNamespace).restore(KvSnapshot(snapshotRows(storageManager.docStatusStorage)))
        session.kv(unifiedSpiMetadataNamespace).putAll(
            mapOf(
                "updatedAt" to Instant.now().toString(),
                "graphOnly" to importedGraphWithoutChunkProvenance,
                "recordCount" to vectorRecords.size,
                "chunkCount" to chunkEntries.size,
                "nodeCount" to graphNodes.size,
                "edgeCount" to graphEdges.size,
            ),
        )
    }

    private suspend fun hydrateLocalIndexFromUnifiedSpi() {
        val session = unifiedSpiSession ?: return
        val graphSnapshot = session.graph(unifiedSpiGraphNamespace).snapshot()
        val chunkSnapshot = session.kv(unifiedSpiChunksNamespace).snapshot()
        val vectorSnapshot = session.vector(unifiedSpiVectorNamespace).snapshot()

        fun rows(name: String) =
            session.kv(name).snapshot().entries.mapValues { (_, row) ->
                asStringMap(row).mapValues { (_, value) -> requireNotNull(value) }
            }
        val documentIds =
            chunkSnapshot.entries.values
                .mapNotNull { asStringMap(it)["full_doc_id"] as? String }
                .toSet()
        val hasOwnership = session.kv(unifiedSpiMetadataNamespace).get("graphOnly") is Boolean
        val documents =
            if (hasOwnership) {
                rows(unifiedSpiDocumentsNamespace)
            } else {
                buildMap {
                    for (id in documentIds) storageManager.fullDocs.getById(id)?.let { put(id, it) }
                }
            }
        val statuses =
            if (hasOwnership) {
                rows(unifiedSpiStatusesNamespace)
            } else {
                buildMap {
                    for (id in documents.keys) storageManager.docStatusStorage.getById(id)?.let { put(id, it) }
                }
            }
        resetLocalDerivedState()
        importedGraphWithoutChunkProvenance =
            session.kv(unifiedSpiMetadataNamespace).get("graphOnly") == true ||
            (
                (documents.isEmpty() || !documents.keys.containsAll(documentIds)) &&
                    (graphSnapshot.nodes.isNotEmpty() || graphSnapshot.edges.isNotEmpty())
            )

        populatePublishedIndex(storageManager, graphSnapshot, chunkSnapshot, vectorSnapshot)
        replaceRows(storageManager.fullDocs, documents)
        replaceRows(storageManager.docStatusStorage, statuses)
        storageManager.persist()
    }

    private suspend fun populatePublishedIndex(
        stores: StorageManager,
        graphSnapshot: GraphSnapshot,
        chunkSnapshot: KvSnapshot,
        vectorSnapshot: VectorSnapshot,
    ) {
        graphSnapshot.nodes.forEach { node ->
            val nodeData = nodeStorageData(asStringMap(node.data), node.id)
            stores.chunkEntityRelationGraph.upsertNode(node.id, nodeData)
            stores.fullEntities.upsert(mapOf(node.id to nodeData.mapValues { it.value as Any }))
        }
        graphSnapshot.edges.forEach { edge ->
            val edgeData = edgeStorageData(asStringMap(edge.data), edge.source, edge.target)
            stores.chunkEntityRelationGraph.upsertEdge(edge.source, edge.target, edgeData)
            val edgeKey = relationKey(edge.source, edge.target)
            stores.fullRelations.upsert(mapOf(edgeKey to edgeData.mapValues { it.value as Any }))
        }

        val chunkUpserts =
            chunkSnapshot.entries
                .mapNotNull { (chunkId, payload) ->
                    val map = asStringMap(payload)
                    if (map.isEmpty()) {
                        null
                    } else {
                        chunkId to map.mapValues { it.value as Any }
                    }
                }.toMap()
        if (chunkUpserts.isNotEmpty()) {
            stores.textChunks.upsert(chunkUpserts)
        }

        val entityVectors =
            vectorSnapshot.records
                .filter { it.metadata["kind"]?.toString() == "entity" }
                .mapNotNull { record ->
                    val entityName =
                        record.metadata["entity_name"]?.toString()?.takeIf { it.isNotBlank() } ?: return@mapNotNull null
                    val content = record.metadata["content"]?.toString() ?: "$entityName\n"
                    computeMd5(entityName) to
                        mapOf(
                            "content" to content,
                            "entity_name" to entityName,
                            "vector" to record.vector.map { it.toFloat() },
                        )
                }.toMap()
        if (entityVectors.isNotEmpty()) {
            stores.entitiesVdb.upsert(entityVectors)
        }

        val relationVectors =
            vectorSnapshot.records
                .filter { it.metadata["kind"]?.toString() == "relation" }
                .mapNotNull { record ->
                    val src = record.metadata["src_id"]?.toString()?.takeIf { it.isNotBlank() } ?: return@mapNotNull null
                    val tgt = record.metadata["tgt_id"]?.toString()?.takeIf { it.isNotBlank() } ?: return@mapNotNull null
                    val content = record.metadata["content"]?.toString() ?: "$src\n$tgt\n"
                    computeMd5(relationKey(minOf(src, tgt), maxOf(src, tgt))) to
                        mapOf(
                            "content" to content,
                            "src_id" to src,
                            "tgt_id" to tgt,
                            "vector" to record.vector.map { it.toFloat() },
                        )
                }.toMap()
        if (relationVectors.isNotEmpty()) {
            stores.relationshipsVdb.upsert(relationVectors)
        }

        val chunkVectors =
            vectorSnapshot.records
                .filter { it.metadata["kind"]?.toString() == "chunk" }
                .mapNotNull { record ->
                    val chunkId = record.metadata["chunk_id"]?.toString()?.takeIf { it.isNotBlank() } ?: return@mapNotNull null
                    val content =
                        record.metadata["content"]?.toString()?.takeIf { it.isNotBlank() } ?: return@mapNotNull null
                    chunkId to
                        mapOf(
                            "content" to content,
                            "full_doc_id" to (record.metadata["full_doc_id"]?.toString() ?: ""),
                            "file_path" to (record.metadata["file_path"]?.toString() ?: "unknown_source"),
                            "vector" to record.vector.map { it.toFloat() },
                        )
                }.toMap()
        val resolvedChunkVectors =
            chunkUpserts +
                chunkVectors.mapValues { (id, vector) ->
                    vector + chunkUpserts[id].orEmpty() + ("vector" to vector.getValue("vector"))
                }
        if (resolvedChunkVectors.isNotEmpty()) {
            stores.chunksVdb.upsert(resolvedChunkVectors)
        }
    }

    private suspend fun retrieveContextFromUnifiedSpi(
        query: String,
        topK: Int,
    ): List<Map<String, Any?>> {
        val session = unifiedSpiSession ?: return emptyList()
        val chunkSnapshot = session.kv(unifiedSpiChunksNamespace).snapshot()
        val lexicalCandidates =
            chunkSnapshot.entries
                .mapNotNull { (id, payload) ->
                    val row = asStringMap(payload)
                    row.takeUnless { it["content"]?.toString().isNullOrBlank() }?.plus("chunk_id" to id)
                }

        if (lexicalCandidates.isNotEmpty()) {
            return lexicalCandidates
                .map { candidate -> candidate to lexicalMatchScore(query, candidate.getValue("content").toString()) }
                .sortedByDescending { it.second }
                .take(topK)
                .map { it.first }
        }

        val queryEmbedding = embedForSpi(query) ?: return emptyList()
        return try {
            session
                .vector(unifiedSpiVectorNamespace, dimensions = queryEmbedding.size, metric = "cosine")
                .query(queryEmbedding, topK = topK.coerceAtLeast(1))
                .mapNotNull { record ->
                    val row = record.metadata
                    if ((row["kind"] == null || row["kind"] == "chunk") && !row["content"]?.toString().isNullOrBlank()) {
                        row + ("chunk_id" to (row["chunk_id"] ?: record.id))
                    } else {
                        null
                    }
                }
        } catch (ex: RuntimeException) {
            logger.warn(ex) { "Unified SPI vector retrieval failed for LightRAG." }
            emptyList()
        }
    }

    private suspend fun resetLocalDerivedState() {
        storageManager.chunkEntityRelationGraph.drop()
        storageManager.entitiesVdb.drop()
        storageManager.relationshipsVdb.drop()
        storageManager.chunksVdb.drop()
        storageManager.fullEntities.drop()
        storageManager.fullRelations.drop()
        storageManager.textChunks.drop()
    }

    private suspend fun inspectGraphFromLocal(): Map<String, Any?> {
        val graph = storageManager.chunkEntityRelationGraph
        val nodes = graph.getAllNodes().mapNotNull { raw -> normalizeNodeForInspect(raw) }
        val edges = graph.getAllEdges().mapNotNull { raw -> normalizeEdgeForInspect(raw) }
        return mapOf(
            "nodes" to nodes,
            "edges" to edges,
            "metadata" to
                mapOf(
                    "nodeCount" to nodes.size,
                    "edgeCount" to edges.size,
                ),
        )
    }

    private fun inspectGraphFromUnifiedSpi(): Map<String, Any?> {
        val session = unifiedSpiSession ?: return emptyMap()
        val snapshot = session.graph(unifiedSpiGraphNamespace).snapshot()
        val nodes =
            snapshot.nodes.map { node ->
                linkedMapOf<String, Any?>("id" to node.id).apply { putAll(node.data) }
            }
        val edges =
            snapshot.edges.map { edge ->
                linkedMapOf<String, Any?>(
                    "source" to edge.source,
                    "target" to edge.target,
                ).apply { putAll(edge.data) }
            }
        return mapOf(
            "nodes" to nodes,
            "edges" to edges,
            "metadata" to
                mapOf(
                    "nodeCount" to nodes.size,
                    "edgeCount" to edges.size,
                    "persistenceBackend" to session.backendId,
                ),
        )
    }

    private suspend fun buildUnifiedSpiVectorRecords(
        nodes: List<GraphNodeRecord>,
        edges: List<GraphEdgeRecord>,
        chunkEntries: Map<String, Any?>,
    ): List<VectorRecord> {
        val records = mutableListOf<VectorRecord>()

        val entityVectors = storageManager.entitiesVdb.getVectorsByIds(nodes.map { computeMd5(it.id) })

        fun edgeId(edge: GraphEdgeRecord) = computeMd5(relationKey(minOf(edge.source, edge.target), maxOf(edge.source, edge.target)))
        val relationVectors = storageManager.relationshipsVdb.getVectorsByIds(edges.map(::edgeId))
        val chunkVectors = storageManager.chunksVdb.getVectorsByIds(chunkEntries.keys.toList())

        nodes.forEach { node ->
            val description = node.data["description"]?.toString().orEmpty()
            val content = "${node.id}\n$description".trim()
            val vector = entityVectors[computeMd5(node.id)]?.map(Float::toDouble) ?: embedForSpi(content) ?: return@forEach
            records +=
                VectorRecord(
                    id = "entity:${node.id}",
                    vector = vector,
                    metadata =
                        mapOf(
                            "kind" to "entity",
                            "entity_name" to node.id,
                            "content" to content,
                        ),
                )
        }

        edges.forEach { edge ->
            val keywords = edge.data["keywords"]?.toString().orEmpty()
            val description = edge.data["description"]?.toString().orEmpty()
            val content = "$keywords\t${edge.source}\n${edge.target}\n$description".trim()
            val vector = relationVectors[edgeId(edge)]?.map(Float::toDouble) ?: embedForSpi(content) ?: return@forEach
            records +=
                VectorRecord(
                    id = "relation:${relationKey(edge.source, edge.target)}",
                    vector = vector,
                    metadata =
                        mapOf(
                            "kind" to "relation",
                            "src_id" to edge.source,
                            "tgt_id" to edge.target,
                            "content" to content,
                        ),
                )
        }

        chunkEntries.forEach { (chunkId, payload) ->
            val row = asStringMap(payload)
            val content = row["content"]?.toString()?.trim().orEmpty()
            if (content.isBlank()) return@forEach
            val vector = chunkVectors[chunkId]?.map(Float::toDouble) ?: embedForSpi(content) ?: return@forEach
            records +=
                VectorRecord(
                    id = "chunk:$chunkId",
                    vector = vector,
                    metadata =
                        mapOf(
                            "kind" to "chunk",
                            "chunk_id" to chunkId,
                            "content" to content,
                            "full_doc_id" to row["full_doc_id"]?.toString().orEmpty(),
                            "file_path" to row["file_path"]?.toString().orEmpty(),
                        ),
                )
        }

        return records
    }

    private fun collectChunkIds(
        nodes: List<GraphNodeRecord>,
        edges: List<GraphEdgeRecord>,
    ): Set<String> {
        val ids = mutableSetOf<String>()
        nodes.forEach { node ->
            ids += chunkIdsFromSource(node.data["source_id"]?.toString())
        }
        edges.forEach { edge ->
            ids += chunkIdsFromSource(edge.data["source_id"]?.toString())
        }
        return ids
    }

    private fun chunkIdsFromSource(sourceId: String?): Set<String> =
        sourceId
            ?.split(Constants.GRAPH_FIELD_SEP)
            ?.map { it.trim() }
            ?.filter { it.isNotBlank() }
            ?.toSet()
            ?: emptySet()

    private fun nodeIdentifier(row: Map<String, Any?>): String? =
        listOf("id", "entity_id", "entity_name", "_id")
            .firstNotNullOfOrNull { key ->
                row[key]?.toString()?.trim()?.takeIf { it.isNotBlank() }
            }

    private fun edgeSource(row: Map<String, Any?>): String? =
        listOf("source", "src_id", "source_id")
            .firstNotNullOfOrNull { key ->
                row[key]?.toString()?.trim()?.takeIf { it.isNotBlank() }
            }

    private fun edgeTarget(row: Map<String, Any?>): String? =
        listOf("target", "tgt_id", "target_id")
            .firstNotNullOfOrNull { key ->
                row[key]?.toString()?.trim()?.takeIf { it.isNotBlank() }
            }

    private fun nodeStorageData(
        row: Map<String, Any?>,
        nodeId: String,
    ): MutableMap<String, String> {
        val nodeData =
            row
                .entries
                .associate { (key, value) -> key to value.toString() }
                .toMutableMap()
        nodeData.remove("id")
        nodeData.remove("_id")
        if (nodeData["entity_id"].isNullOrBlank()) {
            nodeData["entity_id"] = nodeId
        }
        return nodeData
    }

    private fun edgeStorageData(
        row: Map<String, Any?>,
        source: String,
        target: String,
    ): MutableMap<String, String> {
        val edgeData =
            row
                .entries
                .associate { (key, value) -> key to value.toString() }
                .toMutableMap()
        edgeData.remove("id")
        edgeData.remove("_id")
        edgeData.remove("type")
        edgeData.remove("source")
        edgeData.remove("target")
        edgeData.remove("source_id")
        edgeData.remove("target_id")
        edgeData.remove("src_id")
        edgeData.remove("tgt_id")
        edgeData["src_id"] = source
        edgeData["tgt_id"] = target
        edgeData.putIfAbsent("source_id", "")
        return edgeData
    }

    private fun normalizeNodeForInspect(raw: Any?): Map<String, Any?>? {
        val row = asStringMap(raw)
        val id = nodeIdentifier(row) ?: return null
        return linkedMapOf<String, Any?>("id" to id).apply { putAll(row) }
    }

    private fun normalizeEdgeForInspect(raw: Any?): Map<String, Any?>? {
        val row = asStringMap(raw)
        val source = edgeSource(row) ?: return null
        val target = edgeTarget(row) ?: return null
        return linkedMapOf<String, Any?>(
            "source" to source,
            "target" to target,
        ).apply { putAll(row) }
    }

    private fun asStringMap(value: Any?): Map<String, Any?> {
        val map = value as? Map<*, *> ?: return emptyMap()
        return map.entries.associate { (k, v) -> k.toString() to v }
    }

    private fun embedForSpi(text: String): List<Double>? {
        val model = embeddingModelForSpi ?: storageManager.chunksVdb.embeddingFunc
        return try {
            model
                .embed(text)
                .content()
                .vector()
                .map { it.toDouble() }
        } catch (ex: RuntimeException) {
            logger.warn(ex) { "Failed to embed text for LightRAG unified SPI indexing/retrieval." }
            null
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
}
