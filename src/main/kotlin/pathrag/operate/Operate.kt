package pathrag.operate

import shared.eval.Swo69Protocol
import io.github.oshai.kotlinlogging.KotlinLogging
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.sync.withPermit
import kotlinx.coroutines.withContext
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.decodeFromString
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import pathrag.base.BaseGraphStorage
import pathrag.base.BaseKVStorage
import pathrag.base.BaseVectorStorage
import pathrag.base.QueryParam
import pathrag.prompt.Prompts
import pathrag.utils.ResponseCache
import pathrag.utils.Tokenizer
import pathrag.utils.computeArgsHash
import pathrag.utils.computeMdHashId
import pathrag.utils.entityVectorData
import pathrag.utils.relationshipVectorData
import pathrag.utils.relationshipVectorId
import shared.chunking.chunkByTokenSizeWithOverlap
import shared.chunking.hardTruncateStringsByTokenBudget
import kotlin.math.pow

private val logger = KotlinLogging.logger("PathRAG-Operate")
private typealias LlmFunc =
    suspend (
        prompt: String,
        systemPrompt: String?,
        historyMessages: List<Map<String, String>>,
        keywordExtraction: Boolean,
        stream: Boolean,
        maxTokens: Int?,
        hashingKv: Any?,
    ) -> String

@Serializable
private data class LlmEntity(
    @SerialName("entity_name") val entityName: String = "",
    @SerialName("entity_type") val entityType: String = "UNKNOWN",
    val description: String = "",
    @SerialName("source_id") val sourceId: String? = null,
)

@Serializable
private data class LlmRelationship(
    @SerialName("src_id") val srcId: String = "",
    @SerialName("tgt_id") val tgtId: String = "",
    val description: String = "",
    val keywords: String = "",
    val weight: Double = 1.0,
    @SerialName("source_id") val sourceId: String? = null,
)

@Serializable
private data class ExtractionPayload(
    val entities: List<LlmEntity> = emptyList(),
    val relationships: List<LlmRelationship> = emptyList(),
)

@Serializable
private data class KeywordPayload(
    @SerialName("high_level_keywords") val highLevel: List<String> = emptyList(),
    @SerialName("low_level_keywords") val lowLevel: List<String> = emptyList(),
)

/**
 * Split text into overlapping token-based chunks suitable for token-limited processing.
 *
 * @param content The source text to split.
 * @param overlapTokenSize Number of tokens that each chunk should overlap with the previous chunk.
 * @param maxTokenSize Maximum number of tokens per chunk; must be greater than `overlapTokenSize`.
 * @param tiktokenModel Tokenizer model identifier used to encode/decode the text.
 * @return A list of maps, each containing:
 *   - "tokens": Int — the token count for the chunk,
 *   - "content": String — the decoded text of the chunk,
 *   - "chunk_order_index": Int — the zero-based sequence index of the chunk.
 */
fun chunkingByTokenSize(
    content: String,
    overlapTokenSize: Int = 128,
    maxTokenSize: Int = 1024,
    tiktokenModel: String = "gpt-4o-mini",
): List<Map<String, Any>> {
    val chunks =
        chunkByTokenSizeWithOverlap(
            content = content,
            chunkTokenSize = maxTokenSize,
            chunkOverlapTokenSize = overlapTokenSize,
            model = tiktokenModel,
        )
    return chunks.map { chunk ->
        mapOf(
            "tokens" to chunk.tokens,
            "content" to chunk.content,
            "chunk_order_index" to chunk.chunkOrderIndex,
        )
    }
}

/**
 * Basic entity/relationship extraction that mirrors the Python flow shape:
 * - Uses LLM to parse entities/relationships from text chunks
 * - Merges entities by name, ensures graph + VDB consistency
 */
suspend fun extractEntities(
    chunks: Map<String, Map<String, Any>>,
    knowledgeGraphInst: BaseGraphStorage,
    entityVdb: BaseVectorStorage,
    relationshipsVdb: BaseVectorStorage,
    globalConfig: Map<String, Any?>,
    repairExistingVectors: Boolean = false,
    beforeGraphWrite: suspend () -> Unit = {},
): BaseGraphStorage {
    logger.info { "Extracting entities for ${chunks.size} chunks via LLM." }

    @Suppress("UNCHECKED_CAST")
    val llm =
        globalConfig["llm_model_func"] as? LlmFunc ?: run {
            beforeGraphWrite()
            return knowledgeGraphInst
        }

    @Suppress("UNCHECKED_CAST")
    val addonParams = globalConfig["addon_params"] as? Map<String, Any?> ?: emptyMap()

    val language =
        addonParams["language"]?.toString()?.takeIf { it.isNotBlank() } ?: Prompts.DEFAULT_LANGUAGE
    val entityTypes =
        (addonParams["entity_types"] as? List<*>)
            ?.mapNotNull { it?.toString() }
            ?.filter { it.isNotBlank() }
            ?.takeIf { it.isNotEmpty() }
            ?: Prompts.DEFAULT_ENTITY_TYPES
    val exampleNumber = (addonParams["example_number"] as? Number)?.toInt()
    val examples =
        if (exampleNumber != null && exampleNumber > 0 && exampleNumber < Prompts.ENTITY_EXTRACTION_EXAMPLES.size) {
            Prompts.ENTITY_EXTRACTION_EXAMPLES.take(exampleNumber).joinToString("\n")
        } else {
            Prompts.ENTITY_EXTRACTION_EXAMPLES.joinToString("\n")
        }
    val entityExtractMaxGleaning = (globalConfig["entity_extract_max_gleaning"] as? Number)?.toInt() ?: 1

    val orderedChunks = chunks.entries.toList()
    val maxTokensForExtraction = (globalConfig["max_tokens_for_extraction"] as? Int) ?: 2048

    val concurrencyLimit = (globalConfig["max_concurrent_extractions"] as? Number)?.toInt() ?: 16
    val semaphore = kotlinx.coroutines.sync.Semaphore(concurrencyLimit)

    val results =
        coroutineScope {
            orderedChunks
                .map { entry ->
                    async(Dispatchers.Default) {
                        semaphore.withPermit {
                            val (chunkId, chunk) = entry
                            val content = chunk["content"]?.toString().orEmpty()
                            if (content.isBlank()) {
                                return@withPermit Pair(
                                    emptyMap<String, List<Map<String, String>>>(),
                                    emptyMap<Pair<String, String>, List<Map<String, Any?>>>(),
                                )
                            }
                            Swo69Protocol.extracting(chunkId)
                            val prompt =
                                Prompts.render(
                                    Prompts.ENTITY_REL_JSON,
                                    mapOf(
                                        "text" to content,
                                        "language" to language,
                                        "entity_types" to entityTypes.joinToString(", "),
                                        "examples" to examples,
                                    ),
                                )

                            suspend fun requestExtraction(
                                prompt: String,
                                history: List<Map<String, String>>,
                            ): Pair<String, ExtractionPayload> {
                                fun decode(text: String): ExtractionPayload {
                                    check(!Swo69Protocol.enabled || text != Prompts.FAIL_RESPONSE) { "PathRAG extraction request failed" }
                                    val json = extractJsonPayload(text)
                                    if (Swo69Protocol.enabled) {
                                        val objectValue = Json.parseToJsonElement(json) as? JsonObject
                                        require(objectValue?.get("entities") is JsonArray && objectValue["relationships"] is JsonArray) {
                                            "Expected entities and relationships arrays"
                                        }
                                    }
                                    val payload = Json.decodeFromString<ExtractionPayload>(json)
                                    if (Swo69Protocol.enabled) {
                                        require(payload.entities.all { it.entityName.isNotBlank() })
                                        require(payload.relationships.all { it.srcId.isNotBlank() && it.tgtId.isNotBlank() })
                                    }
                                    return payload
                                }
                                val response = llm(prompt, null, history, false, false, maxTokensForExtraction, null)
                                return try {
                                    response to decode(response)
                                } catch (first: IllegalArgumentException) {
                                    logger.warn(first) { "Retrying malformed extraction for chunk $chunkId" }
                                    val retry = llm(prompt, null, history, false, false, maxTokensForExtraction, null)
                                    try {
                                        retry to decode(retry)
                                    } catch (second: IllegalArgumentException) {
                                        if (Swo69Protocol.malformed(chunkId)) return retry to ExtractionPayload()
                                        throw IllegalStateException("Invalid PathRAG extraction JSON for chunk $chunkId", second)
                                    }
                                }
                            }

                            fun appendHistory(
                                history: MutableList<Map<String, String>>,
                                role: String,
                                message: String,
                            ) {
                                history.add(mapOf("role" to role, "content" to message))
                            }

                            val (response, initialPayload) = requestExtraction(prompt, emptyList())
                            var payload = initialPayload
                            val history = mutableListOf<Map<String, String>>()
                            appendHistory(history, "user", prompt)
                            appendHistory(history, "assistant", response)
                            if (entityExtractMaxGleaning > 0) {
                                for (gleanIndex in 0 until entityExtractMaxGleaning) {
                                    val (gleanResponse, gleanPayload) =
                                        requestExtraction(Prompts.ENTITY_CONTINUE_JSON, history)
                                    appendHistory(history, "user", Prompts.ENTITY_CONTINUE_JSON)
                                    appendHistory(history, "assistant", gleanResponse)
                                    payload =
                                        ExtractionPayload(
                                            entities = payload.entities + gleanPayload.entities,
                                            relationships = payload.relationships + gleanPayload.relationships,
                                        )

                                    if (gleanIndex == entityExtractMaxGleaning - 1) break
                                    val ifLoopResponse =
                                        llm(
                                            Prompts.ENTITY_IF_LOOP_JSON,
                                            null,
                                            history,
                                            false,
                                            false,
                                            maxTokensForExtraction,
                                            null,
                                        ).trim().trim('"', '\'').lowercase()
                                    appendHistory(history, "user", Prompts.ENTITY_IF_LOOP_JSON)
                                    appendHistory(history, "assistant", ifLoopResponse)
                                    if (ifLoopResponse != "yes") break
                                }
                            }

                            val entities = payload.entities.filter { it.entityName.isNotBlank() }
                            val relationships = payload.relationships.filter { it.srcId.isNotBlank() && it.tgtId.isNotBlank() }

                            val nodes =
                                entities
                                    .mapNotNull { ent ->
                                        val name = normalizeId(ent.entityName)
                                        if (name.isBlank()) return@mapNotNull null
                                        val entityType = ent.entityType.ifBlank { "UNKNOWN" }.uppercase()
                                        mapOf(
                                            "entity_type" to entityType,
                                            "description" to ent.description,
                                            "source_id" to chunkId,
                                            "entity_name" to name,
                                        )
                                    }.groupBy { it["entity_name"].orEmpty() }

                            val edges =
                                relationships
                                    .mapNotNull { rel ->
                                        val src = normalizeId(rel.srcId)
                                        val tgt = normalizeId(rel.tgtId)
                                        if (src.isBlank() || tgt.isBlank()) return@mapNotNull null
                                        Swo69Protocol.relation(src, tgt)
                                        mapOf(
                                            "src_id" to src,
                                            "tgt_id" to tgt,
                                            "weight" to rel.weight,
                                            "description" to rel.description,
                                            "keywords" to rel.keywords,
                                            "source_id" to chunkId,
                                        )
                                    }.groupBy {
                                        Pair(
                                            it["src_id"]?.toString().orEmpty(),
                                            it["tgt_id"]?.toString().orEmpty(),
                                        )
                                    }

                            Pair(nodes, edges)
                        }
                    }
                }.awaitAll()
        }

    val maybeNodes = mutableMapOf<String, MutableList<Map<String, String>>>()
    val maybeEdges = mutableMapOf<Pair<String, String>, MutableList<Map<String, Any?>>>()
    for ((nodes, edges) in results) {
        nodes.forEach { (k, v) ->
            if (k.isBlank()) return@forEach
            val bucket = maybeNodes.getOrPut(k) { mutableListOf() }
            bucket.addAll(v)
        }
        edges.forEach { (k, v) ->
            if (k.first.isBlank() || k.second.isBlank()) return@forEach
            val bucket = maybeEdges.getOrPut(k) { mutableListOf() }
            bucket.addAll(v)
        }
    }

    beforeGraphWrite()

    val allEntitiesData =
        coroutineScope {
            maybeNodes
                .map { (name, data) ->
                    async(Dispatchers.Default) {
                        mergeNodesThenUpsert(name, data, knowledgeGraphInst, globalConfig, llm, language)
                    }
                }.awaitAll()
        }

    val placeholderDescriptions = mutableMapOf<String, MutableList<String>>()
    val placeholderSourceIds = mutableMapOf<String, MutableList<String>>()
    for ((key, data) in maybeEdges) {
        val descriptions =
            data
                .mapNotNull { it["description"]?.toString() }
                .filter { it.isNotBlank() }
        val sourceIds =
            data
                .mapNotNull { it["source_id"]?.toString() }
                .filter { it.isNotBlank() }
        for (nodeId in listOf(key.first, key.second)) {
            placeholderDescriptions.getOrPut(nodeId) { mutableListOf() }.addAll(descriptions)
            placeholderSourceIds.getOrPut(nodeId) { mutableListOf() }.addAll(sourceIds)
        }
    }

    val placeholderNodeIds = (placeholderDescriptions.keys + placeholderSourceIds.keys).toSet()
    for (nodeId in placeholderNodeIds) {
        if (knowledgeGraphInst.getNode(nodeId) != null) continue
        val description =
            placeholderDescriptions
                .getOrDefault(nodeId, mutableListOf())
                .filter { it.isNotBlank() }
                .toSortedSet()
                .joinToString(Prompts.GRAPH_FIELD_SEP)
        val sourceId =
            placeholderSourceIds
                .getOrDefault(nodeId, mutableListOf())
                .filter { it.isNotBlank() }
                .toSet()
                .joinToString(Prompts.GRAPH_FIELD_SEP)
        knowledgeGraphInst.upsertNode(
            nodeId,
            mapOf(
                "source_id" to sourceId,
                "description" to description,
                "entity_type" to "UNKNOWN",
            ),
        )
    }

    val allRelationshipsData =
        coroutineScope {
            maybeEdges
                .map { (key, data) ->
                    async(Dispatchers.Default) {
                        mergeEdgesThenUpsert(key.first, key.second, data, knowledgeGraphInst, globalConfig, llm, language)
                    }
                }.awaitAll()
        }

    fun belongsToRetry(row: Map<String, Any?>): Boolean =
        splitBySep(row["source_id"]?.toString().orEmpty(), Prompts.GRAPH_FIELD_SEP).any { it in chunks }

    val entitiesToIndex =
        if (repairExistingVectors) {
            val updated = allEntitiesData.mapNotNull { it["entity_name"] }.toSet()
            allEntitiesData +
                knowledgeGraphInst.nodes().filterNot { it in updated }.mapNotNull { name ->
                    knowledgeGraphInst.getNode(name)?.takeIf(::belongsToRetry)?.let {
                        mapOf(
                            "entity_name" to name,
                            "description" to it["description"]?.toString().orEmpty(),
                            "source_id" to it["source_id"]?.toString().orEmpty(),
                        )
                    }
                }
        } else {
            allEntitiesData
        }
    val relationshipsToIndex =
        if (repairExistingVectors) {
            val updated = allRelationshipsData.map { it["src_id"] to it["tgt_id"] }.toSet()
            allRelationshipsData +
                knowledgeGraphInst.edges().filterNot { it in updated }.mapNotNull { (src, tgt) ->
                    knowledgeGraphInst.getEdge(src, tgt)?.takeIf(::belongsToRetry)?.plus(mapOf("src_id" to src, "tgt_id" to tgt))
                }
        } else {
            allRelationshipsData
        }

    if (entitiesToIndex.isNotEmpty()) {
        val toStore =
            entitiesToIndex
                .mapNotNull { ent ->
                    val entityName = ent["entity_name"] ?: return@mapNotNull null
                    val id = computeMdHashId(entityName, prefix = "ent-")
                    id to entityVectorData(entityName, ent)
                }.toMap()
        entityVdb.upsert(toStore)
    }

    if (relationshipsToIndex.isNotEmpty()) {
        val toStore =
            relationshipsToIndex
                .mapNotNull { edge ->
                    val src = edge["src_id"]?.toString() ?: return@mapNotNull null
                    val tgt = edge["tgt_id"]?.toString() ?: return@mapNotNull null
                    relationshipVectorId(src, tgt) to relationshipVectorData(src, tgt, edge)
                }.toMap()
        relationshipsVdb.upsert(toStore)
    }

    return knowledgeGraphInst
}

private suspend fun mergeNodesThenUpsert(
    entityName: String,
    nodesData: List<Map<String, String>>,
    knowledgeGraphInst: BaseGraphStorage,
    globalConfig: Map<String, Any?>,
    llm: LlmFunc,
    language: String,
): Map<String, String> {
    val alreadyEntityTypes = mutableListOf<String>()
    val alreadySourceIds = mutableListOf<String>()
    val alreadyDescriptions = mutableListOf<String>()

    val alreadyNode = knowledgeGraphInst.getNode(entityName)
    if (alreadyNode != null) {
        alreadyEntityTypes.add(alreadyNode["entity_type"]?.toString().orEmpty())
        alreadySourceIds.addAll(splitBySep(alreadyNode["source_id"]?.toString().orEmpty(), Prompts.GRAPH_FIELD_SEP))
        alreadyDescriptions.addAll(splitBySep(alreadyNode["description"]?.toString().orEmpty(), Prompts.GRAPH_FIELD_SEP))
    }

    val entityType =
        (nodesData.mapNotNull { it["entity_type"] } + alreadyEntityTypes)
            .groupingBy { it }
            .eachCount()
            .maxByOrNull { it.value }
            ?.key
            .orEmpty()
            .ifBlank { "UNKNOWN" }
    var description =
        (nodesData.mapNotNull { it["description"] } + alreadyDescriptions)
            .filter { it.isNotBlank() }
            .toSortedSet()
            .joinToString(Prompts.GRAPH_FIELD_SEP)
    val sourceId =
        (nodesData.mapNotNull { it["source_id"] } + alreadySourceIds)
            .filter { it.isNotBlank() }
            .toSet()
            .joinToString(Prompts.GRAPH_FIELD_SEP)
    description = handleEntityRelationSummary(entityName, description, globalConfig, llm, language)

    val nodeData =
        mapOf(
            "entity_type" to entityType,
            "description" to description,
            "source_id" to sourceId,
        )
    knowledgeGraphInst.upsertNode(entityName, nodeData)
    return nodeData + mapOf("entity_name" to entityName)
}

private suspend fun mergeEdgesThenUpsert(
    srcId: String,
    tgtId: String,
    edgesData: List<Map<String, Any?>>,
    knowledgeGraphInst: BaseGraphStorage,
    globalConfig: Map<String, Any?>,
    llm: LlmFunc,
    language: String,
): Map<String, Any?> {
    val alreadyWeights = mutableListOf<Double>()
    val alreadySourceIds = mutableListOf<String>()
    val alreadyDescriptions = mutableListOf<String>()
    val alreadyKeywords = mutableListOf<String>()

    val alreadyEdge = knowledgeGraphInst.getEdge(srcId, tgtId)
    if (alreadyEdge != null) {
        alreadyWeights.add((alreadyEdge["weight"] as? Number)?.toDouble() ?: 0.0)
        alreadySourceIds.addAll(splitBySep(alreadyEdge["source_id"]?.toString().orEmpty(), Prompts.GRAPH_FIELD_SEP))
        alreadyDescriptions.addAll(splitBySep(alreadyEdge["description"]?.toString().orEmpty(), Prompts.GRAPH_FIELD_SEP))
        alreadyKeywords.addAll(splitBySep(alreadyEdge["keywords"]?.toString().orEmpty(), Prompts.GRAPH_FIELD_SEP))
    }

    val weight =
        edgesData
            .filterNot { it["source_id"] in alreadySourceIds }
            .mapNotNull { (it["weight"] as? Number)?.toDouble() } + alreadyWeights
    var description =
        (edgesData.mapNotNull { it["description"]?.toString() } + alreadyDescriptions)
            .filter { it.isNotBlank() }
            .toSortedSet()
            .joinToString(Prompts.GRAPH_FIELD_SEP)
    val keywords =
        (edgesData.mapNotNull { it["keywords"]?.toString() } + alreadyKeywords)
            .filter { it.isNotBlank() }
            .toSortedSet()
            .joinToString(Prompts.GRAPH_FIELD_SEP)
    val sourceId =
        (edgesData.mapNotNull { it["source_id"]?.toString() } + alreadySourceIds)
            .filter { it.isNotBlank() }
            .toSet()
            .joinToString(Prompts.GRAPH_FIELD_SEP)

    description = handleEntityRelationSummary("($srcId, $tgtId)", description, globalConfig, llm, language)
    knowledgeGraphInst.upsertEdge(
        srcId,
        tgtId,
        mapOf(
            "weight" to weight.sum(),
            "description" to description,
            "keywords" to keywords,
            "source_id" to sourceId,
        ),
    )

    return mapOf(
        "src_id" to srcId,
        "tgt_id" to tgtId,
        "description" to description,
        "keywords" to keywords,
        "source_id" to sourceId,
        "weight" to weight.sum(),
    )
}

private suspend fun handleEntityRelationSummary(
    entityOrRelationName: String,
    description: String,
    globalConfig: Map<String, Any?>,
    llm: LlmFunc,
    language: String,
): String {
    if (description.isBlank()) return description
    val llmMaxTokens = (globalConfig["llm_model_max_token_size"] as? Number)?.toInt() ?: 32768
    val tiktokenModelName = globalConfig["tiktoken_model_name"]?.toString()?.ifBlank { "gpt-4o-mini" } ?: "gpt-4o-mini"
    val summaryMaxTokens = (globalConfig["entity_summary_to_max_tokens"] as? Number)?.toInt() ?: 500

    val tokens = Tokenizer.encode(description, tiktokenModelName)
    if (tokens.size < summaryMaxTokens) return description
    val useDescription = Tokenizer.decode(tokens.take(llmMaxTokens), tiktokenModelName)
    val context =
        mapOf(
            "entity_name" to entityOrRelationName,
            "description_list" to splitBySep(useDescription, Prompts.GRAPH_FIELD_SEP).toString(),
            "language" to language,
        )
    val prompt = Prompts.render(Prompts.SUMMARIZE_ENTITY_DESCRIPTIONS, context)
    logger.debug { "Trigger summary: $entityOrRelationName" }
    return llm(prompt, null, emptyList(), false, false, summaryMaxTokens, null)
}

private fun splitBySep(
    value: String,
    sep: String,
): List<String> =
    value
        .split(sep)
        .map { it.trim() }
        .filter { it.isNotBlank() }

private fun extractJsonPayload(response: String): String {
    val trimmed = response.trim()
    val fencedRegex = Regex("```(?:json)?\\s*([\\s\\S]*?)\\s*```", setOf(RegexOption.IGNORE_CASE, RegexOption.DOT_MATCHES_ALL))
    val fencedMatch = fencedRegex.find(trimmed)
    if (fencedMatch != null) {
        return fencedMatch.groupValues[1].trim()
    }
    val firstBrace = trimmed.indexOf('{')
    val lastBrace = trimmed.lastIndexOf('}')
    if (firstBrace != -1 && lastBrace > firstBrace) {
        return trimmed.substring(firstBrace, lastBrace + 1).trim()
    }
    return trimmed
}

/**
 * Normalize an identifier by removing surrounding double quotes and converting to uppercase.
 *
 * @param id The identifier to normalize; may include surrounding double quotes.
 * @return The normalized identifier with no surrounding double quotes and in uppercase.
 */
private fun normalizeId(id: String): String =
    id
        .trim()
        .trim('"')
        .trim()
        .uppercase()

/**
 * Run a retrieval-augmented generation (RAG) query backed by the knowledge graph using the configured mode.
 *
 * Dispatches the query to one of the mode-specific runners ("local", "global", "hybrid"), extracts keywords,
 * composes the system context, and caches the result when a ResponseCache is provided.
 *
 * @param query The user's query text.
 * @param knowledgeGraphInst Graph storage instance used for node/edge lookups and path computations.
 * @param entitiesVdb Vector database storing entity embeddings and metadata.
 * @param relationshipsVdb Vector database storing relationship embeddings and metadata.
 * @param textChunksDb Key-value storage containing text chunks referenced by source IDs.
 * @param queryParam Parameters controlling retrieval and response behavior (mode, topK, streaming, etc.).
 * @param globalConfig Global configuration map used for keyword extraction and other runtime options.
 * @param llmModel LLM call function used to generate keywords and final responses. It receives prompt, optional system prompt,
 *                 conversation history, keywordExtraction flag, streaming flag, optional maxTokens, and an optional hashingKv.
 * @param hashingKv Optional response cache used to read/write cached responses keyed by the query and mode.
 *
 * @return The generated response string for the query.
 * @throws IllegalArgumentException If `queryParam.mode` is not one of "local", "global", or "hybrid".
 */
suspend fun kgQuery(
    query: String,
    knowledgeGraphInst: BaseGraphStorage,
    entitiesVdb: BaseVectorStorage,
    relationshipsVdb: BaseVectorStorage,
    textChunksDb: BaseKVStorage<Map<String, Any>>,
    queryParam: QueryParam,
    globalConfig: Map<String, Any?>,
    llmModel: suspend (
        prompt: String,
        systemPrompt: String?,
        historyMessages: List<Map<String, String>>,
        keywordExtraction: Boolean,
        stream: Boolean,
        maxTokens: Int?,
        hashingKv: Any?,
    ) -> String,
    hashingKv: ResponseCache? = null,
    contextLock: Mutex? = null,
): String =
    withContext(Dispatchers.Default) {
        val (llKeywords, hlKeywords) = extractKeywords(llmModel, query, globalConfig)

        suspend fun buildContext(): String =
            renderGraphContext(
                queryParam,
                knowledgeGraphInst,
                { if (llKeywords.isBlank()) emptyList() else entitiesVdb.query(llKeywords, queryParam.topK) },
                { if (hlKeywords.isBlank()) emptyList() else relationshipsVdb.query(hlKeywords, queryParam.topK) },
                { ids -> textChunksDb.getByIds(ids) },
            )
        val context = contextLock?.withLock { buildContext() } ?: buildContext()
        if (queryParam.onlyNeedContext) return@withContext context

        generateAnswerFromContext(query, queryParam, context, llmModel, hashingKv)
    }

internal suspend fun generateAnswerFromContext(
    query: String,
    queryParam: QueryParam,
    context: String,
    llmModel: LlmFunc,
    hashingKv: ResponseCache?,
): String {
    val systemPrompt =
        Prompts.render(
            Prompts.RAG_RESPONSE,
            mapOf("response_type" to queryParam.responseType, "context_data" to context),
        )
    if (queryParam.onlyNeedPrompt) return systemPrompt

    if (context.isBlank()) return Prompts.FAIL_RESPONSE

    val responseCache = hashingKv.takeUnless { queryParam.stream }
    val argsHash = computeArgsHash(queryParam, query, systemPrompt)
    val cached = responseCache?.handleCache(argsHash, query, queryParam.mode, allowSimilar = false)
    if (cached != null) return cached

    val response = llmModel(query, systemPrompt, emptyList(), false, queryParam.stream, null, null)
    responseCache?.upsert(queryParam.mode, argsHash, response, query)
    return response
}

internal suspend fun renderGraphContext(
    param: QueryParam,
    graph: BaseGraphStorage,
    entityHits: suspend () -> List<Map<String, Any?>>,
    relationshipHits: suspend () -> List<Map<String, Any?>>,
    loadChunks: suspend (List<String>) -> List<Map<String, Any>?>,
): String {
    val sections =
        when (param.mode.lowercase()) {
            "local" -> {
                listOf(getNodeData(entityHits(), graph, loadChunks, param))
            }

            "global" -> {
                listOf(getEdgeData(relationshipHits(), graph, loadChunks, param))
            }

            "hybrid" -> {
                listOf(
                    getEdgeData(relationshipHits(), graph, loadChunks, param),
                    getNodeData(entityHits(), graph, loadChunks, param),
                )
            }

            else -> {
                throw IllegalArgumentException("Unknown query mode: ${param.mode}. Supported modes: local, global, hybrid")
            }
        }.filter { it.entities.rows.isNotEmpty() || it.relations.rows.isNotEmpty() || it.sources.isNotEmpty() }
    val sources = sections.flatMap { it.sources }.distinctBy { it.getValue("_chunk_id") }
    val sourceTable =
        ContextTable(
            "Sources",
            listOf("id", "content"),
            sources.mapIndexed { id, source -> listOf(id.toString(), source.getValue("content").toString()) },
        )
    val tablesBySection =
        sections.mapIndexed { index, section ->
            buildList {
                add(section.entities)
                if (index == 0 && section.relations.reverseForPrompt) add(sourceTable)
                add(section.relations)
                if (index == 0 && !section.relations.reverseForPrompt) add(sourceTable)
            }.filter { it.rows.isNotEmpty() }
        }
    val tables = tablesBySection.flatten()

    fun render(selection: List<List<Int>>): String {
        var index = 0
        return buildString {
            for ((n, section) in sections.withIndex()) {
                var needsHeading = true
                for (table in tablesBySection[n]) {
                    val indices = selection[index++]
                    if (indices.isEmpty()) continue
                    if (needsHeading) {
                        if (isNotEmpty()) append('\n')
                        append("-----${section.name}-information-----")
                        needsHeading = false
                    }
                    append('\n').append(table.render(indices))
                }
            }
        }
    }

    val candidates = tables.map { it.rows.indices.toList() }
    val full = render(candidates)
    val budget =
        if (param.mode.equals("hybrid", ignoreCase = true)) {
            minOf(param.maxTokenForTextUnit, param.maxContextTokens ?: Int.MAX_VALUE)
        } else {
            param.maxContextTokens ?: return full
        }
    if (budget <= 0) return ""
    if (Tokenizer.count(full) <= budget) return full
    val selected = tables.map { mutableListOf<Int>() }
    var remaining = budget
    val sectionForTable = tablesBySection.flatMapIndexed { section, entries -> entries.map { section } }
    val selectedSections = mutableSetOf<Int>()
    val order = tables.indices.sortedBy { if (tables[it] === sourceTable) 0 else 1 }
    val positions = IntArray(tables.size)
    val additions = mutableListOf<Int>()
    while (remaining > 0) {
        var hasCandidate = false
        for (index in order) {
            val row = candidates[index].getOrNull(positions[index]++) ?: continue
            hasCandidate = true
            val cost = tables[index].rowTokens(row, first = selected[index].isEmpty())
            val section = sectionForTable[index]
            val headingCost = if (section in selectedSections) 0 else Tokenizer.count("\n-----${sections[section].name}-information-----")
            if (cost + headingCost > remaining) continue
            selectedSections.add(section)
            selected[index].add(row)
            additions.add(index)
            remaining -= cost + headingCost
        }
        if (!hasCandidate) break
    }

    // CSV row boundaries and Markdown fences affect the final token count.
    var context = render(selected)
    while (Tokenizer.count(context) > budget && additions.isNotEmpty()) {
        selected[additions.removeLast()].removeLast()
        context = render(selected)
    }
    return context
}

private data class ContextTable(
    val title: String,
    val headers: List<String>,
    val rows: List<List<String>> = emptyList(),
    val reverseForPrompt: Boolean = false,
) {
    private val serializedRows = rows.map(::serializeCsvRow)
    private val header = serializeCsvRow(headers)

    private val longestBacktickRun = serializedRows.map { row -> backtickRuns.findAll(row).maxOfOrNull { it.value.length } ?: 0 }

    fun render(indices: List<Int>): String =
        buildString {
            val fence = "`".repeat(maxOf(3, 1 + indices.maxOf { longestBacktickRun[it] }))
            append("-----$title-----\n").append(fence).append("csv\n")
            append(header)
            for (index in if (reverseForPrompt) indices.asReversed() else indices) append('\n').append(serializedRows[index])
            append('\n').append(fence)
        }

    fun rowTokens(
        index: Int,
        first: Boolean,
    ): Int = Tokenizer.count("\n" + if (first) render(listOf(index)) else serializedRows[index])
}

private val backtickRuns = Regex("`{3,}")

private data class ContextSection(
    val name: String,
    val entities: ContextTable,
    val relations: ContextTable,
    val sources: List<Map<String, Any>>,
)

private fun firstSourceId(vararg values: Any?): String =
    values.firstNotNullOfOrNull { it?.toString()?.takeIf(String::isNotBlank) }.orEmpty()

private suspend fun getNodeData(
    results: List<Map<String, Any?>>,
    knowledgeGraphInst: BaseGraphStorage,
    loadChunks: suspend (List<String>) -> List<Map<String, Any>?>,
    queryParam: QueryParam,
): ContextSection {
    val nodeDatas =
        results.mapNotNull { res ->
            val name = res["entity_name"]?.toString() ?: res["content"]?.toString()
            if (name != null) {
                val node = knowledgeGraphInst.getNode(name) ?: return@mapNotNull null
                val degree = knowledgeGraphInst.nodeDegree(name)
                val desc = node["description"] ?: res["content"]
                mapOf(
                    "entity_name" to name,
                    "entity_type" to (node["entity_type"] ?: "UNKNOWN"),
                    "description" to (desc ?: ""),
                    "rank" to degree,
                    "source_id" to firstSourceId(node["source_id"], res["source_id"], res["full_doc_id"]),
                )
            } else {
                null
            }
        }

    val textUnits = findMostRelatedTextUnitFromEntities(nodeDatas, knowledgeGraphInst, queryParam, loadChunks)
    val paths = buildPathRelations(nodeDatas, knowledgeGraphInst, queryParam)

    val entities =
        ContextTable(
            "low-level entity information",
            listOf("id", "entity", "type", "description", "rank"),
            nodeDatas.mapIndexed { idx, n ->
                listOf(
                    idx.toString(),
                    n["entity_name"].toString(),
                    n["entity_type"].toString(),
                    n["description"].toString(),
                    n["rank"].toString(),
                )
            },
        )
    val relations =
        ContextTable(
            "low-level relationship information",
            listOf("context"),
            paths.map { listOf(it) },
            reverseForPrompt = true,
        )
    return ContextSection("local", entities, relations, textUnits)
}

private suspend fun findMostRelatedTextUnitFromEntities(
    nodeDatas: List<Map<String, Any>>,
    graph: BaseGraphStorage,
    queryParam: QueryParam,
    loadChunks: suspend (List<String>) -> List<Map<String, Any>?>,
): List<Map<String, Any>> {
    val firstSeed = mutableMapOf<String, Int>()
    val support = mutableMapOf<String, Int>()
    val neighborSources = mutableMapOf<String, Set<String>>()
    nodeDatas.forEachIndexed { index, node ->
        val sources = sourceIds(node)
        val name = node.getValue("entity_name").toString()
        for (id in sources) firstSeed.putIfAbsent(id, index)
        for ((source, target) in graph.getNodeEdges(name).orEmpty()) {
            if (source != name) continue
            val shared = neighborSources.getOrPut(target) { sourceIds(graph.getNode(target).orEmpty()).toSet() }
            for (id in sources) if (id in shared) support[id] = support.getOrDefault(id, 0) + 1
        }
    }
    val ordered = firstSeed.keys.sortedWith(compareBy<String> { firstSeed.getValue(it) }.thenByDescending { support.getOrDefault(it, 0) })
    return readSources(ordered, queryParam, loadChunks)
}

private fun sourceIds(row: Map<String, Any?>): List<String> =
    row["source_id"]
        ?.toString()
        ?.split(Prompts.GRAPH_FIELD_SEP, ",")
        ?.map { it.trim() }
        ?.filter { it.isNotEmpty() }
        .orEmpty()

private suspend fun readSources(
    ids: List<String>,
    param: QueryParam,
    loadChunks: suspend (List<String>) -> List<Map<String, Any>?>,
): List<Map<String, Any>> {
    val valid =
        ids.zip(loadChunks(ids)).mapNotNull { (id, chunk) ->
            chunk?.takeIf { !it["content"]?.toString().isNullOrBlank() }?.plus("_chunk_id" to id)
        }
    return truncateByToken(valid, param.maxTokenForTextUnit)
}

private suspend fun buildPathRelations(
    nodeDatas: List<Map<String, Any>>,
    knowledgeGraphInst: BaseGraphStorage,
    queryParam: QueryParam,
): List<String> {
    val targetNodes = nodeDatas.mapNotNull { it["entity_name"]?.toString() }.distinct()
    if (targetNodes.size < 2) return emptyList()

    val edgesList = knowledgeGraphInst.edges()
    val adjacency = mutableMapOf<String, MutableSet<String>>()
    edgesList.forEach { (u, v) ->
        adjacency.computeIfAbsent(u) { mutableSetOf() }.add(v)
        adjacency.computeIfAbsent(v) { mutableSetOf() }.add(u)
    }
    if (adjacency.isEmpty()) return emptyList()

    val targets = targetNodes.toSet()
    val routes = mutableMapOf<Pair<String, String>, MutableList<List<String>>>()

    fun visit(path: List<String>) {
        val current = path.last()
        if (path.size > 1 && current in targets) {
            routes.getOrPut(path.first() to current) { mutableListOf() }.add(path)
        }
        if (path.size == 4) return
        for (neighbor in adjacency[current].orEmpty()) {
            if (neighbor !in path) visit(path + neighbor)
        }
    }
    for (seed in targetNodes) visit(listOf(seed))

    val seedRank = targetNodes.withIndex().associate { it.value to it.index }
    val rankedPaths =
        routes
            .flatMap { (endpoints, paths) -> scorePathFlows(endpoints.first, endpoints.second, paths) }
            .sortedWith(
                compareByDescending<Pair<List<String>, Double>> { it.second }
                    .thenBy { seedRank.getValue(it.first.first()) }
                    .thenBy { seedRank.getValue(it.first.last()) }
                    .thenComparator { a, b -> compareNodeSequences(a.first, b.first) },
            )

    suspend fun describePath(path: List<String>): String? {
        suspend fun nodeDesc(id: String): String {
            val n = knowledgeGraphInst.getNode(id) ?: return "The entity $id"
            val t = n["entity_type"] ?: "UNKNOWN"
            val d = n["description"] ?: ""
            return "The entity $id is a $t with the description($d)"
        }

        suspend fun edgeDesc(
            u: String,
            v: String,
        ): String? {
            val e = knowledgeGraphInst.getEdge(u, v) ?: knowledgeGraphInst.getEdge(v, u)
            val kw = e?.get("keywords")?.toString().orEmpty()
            val desc = e?.get("description")?.toString().orEmpty()
            if (kw.isBlank() && desc.isBlank()) return null
            val edgeInfo = listOfNotNull(desc.takeIf { it.isNotBlank() }, kw.takeIf { it.isNotBlank() }).joinToString("; ")
            return "through edge($edgeInfo) to connect to $u and $v."
        }
        return when (path.size) {
            2 -> {
                val (s, t) = path
                val e = edgeDesc(s, t) ?: return null
                "${nodeDesc(s)} $e ${nodeDesc(t)}"
            }

            3 -> {
                val (s, b, t) = path
                val e1 = edgeDesc(s, b) ?: return null
                val e2 = edgeDesc(b, t) ?: return null
                "${nodeDesc(s)} $e1 ${nodeDesc(b)} and ${nodeDesc(b)} $e2 ${nodeDesc(t)}"
            }

            4 -> {
                val s = path[0]
                val b1 = path[1]
                val b2 = path[2]
                val t = path[3]
                val e1 = edgeDesc(s, b1) ?: return null
                val e2 = edgeDesc(b1, b2) ?: return null
                val e3 = edgeDesc(b2, t) ?: return null
                "${nodeDesc(s)} $e1 ${nodeDesc(b1)} and ${nodeDesc(b1)} $e2 ${nodeDesc(b2)} and ${nodeDesc(b2)} $e3 ${nodeDesc(t)}"
            }

            else -> {
                null
            }
        }
    }

    val described = mutableListOf<String>()
    val seen = mutableSetOf<List<String>>()
    for ((path, _) in rankedPaths) {
        val key = if (path.first() <= path.last()) path else path.asReversed()
        if (key in seen) continue
        val description = describePath(path) ?: continue
        seen.add(key)
        described.add(description)
        if (described.size == 15) break
    }

    val truncated =
        truncateByToken(described.map { mapOf("content" to it) }, queryParam.maxTokenForLocalContext)
            .map { it["content"].toString() }
    return truncated
}

private fun <T : Map<String, Any?>> truncateByToken(
    list: List<T>,
    maxToken: Int,
    model: String = "gpt-4o-mini",
    field: String = "content",
): List<T> {
    val keptContents =
        hardTruncateStringsByTokenBudget(
            items = list.map { it[field]?.toString().orEmpty() },
            maxTokenSize = maxToken,
            model = model,
            includePartialLastItem = false,
        )
    return list.take(keptContents.size)
}

private fun serializeCsvRow(row: List<String>): String = row.joinToString(",") { escapeCsvField(it) }

private fun escapeCsvField(value: String): String {
    val needsQuotes = value.contains(',') || value.contains('\n') || value.contains('\r') || value.contains('"')
    if (!needsQuotes) return value
    val escaped = value.replace("\"", "\"\"")
    return "\"$escaped\""
}

internal suspend fun extractKeywords(
    llmModel: suspend (
        prompt: String,
        systemPrompt: String?,
        historyMessages: List<Map<String, String>>,
        keywordExtraction: Boolean,
        stream: Boolean,
        maxTokens: Int?,
        hashingKv: Any?,
    ) -> String,
    query: String,
    globalConfig: Map<String, Any?>,
): Pair<String, String> {
    val configuredHigh =
        (globalConfig["fixed_high_level_keywords"] as? Collection<*>)
            ?.mapNotNull { it?.toString()?.takeIf { s -> s.isNotBlank() } }
            ?: emptyList()
    val configuredLow =
        (globalConfig["fixed_low_level_keywords"] as? Collection<*>)
            ?.mapNotNull { it?.toString()?.takeIf { s -> s.isNotBlank() } }
            ?: emptyList()
    if (configuredHigh.isNotEmpty() || configuredLow.isNotEmpty()) {
        val hl = configuredHigh.joinToString(", ")
        val ll = configuredLow.joinToString(", ")
        return ll to hl
    }

    val examples = (globalConfig["keywords_examples"] as? String).orEmpty()
    val prompt =
        Prompts.render(
            Prompts.KEYWORDS_EXTRACTION,
            mapOf(
                "query" to query,
                "examples" to examples,
            ),
        )
    val raw = llmModel(prompt, null, emptyList(), true, false, 512, null)
    val parsed =
        runCatching { Json.decodeFromString<KeywordPayload>(extractJsonPayload(raw)) }
            .getOrElse { KeywordPayload() }
    val hl = parsed.highLevel.filter(String::isNotBlank).joinToString(", ")
    val ll = parsed.lowLevel.filter(String::isNotBlank).joinToString(", ")
    return ll to hl
}

private suspend fun getEdgeData(
    results: List<Map<String, Any?>>,
    knowledgeGraphInst: BaseGraphStorage,
    loadChunks: suspend (List<String>) -> List<Map<String, Any>?>,
    queryParam: QueryParam,
): ContextSection {
    val degrees = mutableMapOf<String, Int>()

    suspend fun degree(id: String): Int = degrees.getOrPut(id) { knowledgeGraphInst.nodeDegree(id) }
    val candidates =
        results
            .mapNotNull { res ->
                val src = res["src_id"]?.toString()
                val tgt = res["tgt_id"]?.toString()
                if (src != null && tgt != null) {
                    val edge = knowledgeGraphInst.getEdge(src, tgt)
                    if (edge != null) {
                        edge +
                            mapOf(
                                "rank" to degree(src) + degree(tgt),
                                "src_id" to src,
                                "tgt_id" to tgt,
                                "source_id" to firstSourceId(edge["source_id"], res["source_id"], res["full_doc_id"]),
                            )
                    } else {
                        null
                    }
                } else {
                    null
                }
            }.distinctBy { it["src_id"] to it["tgt_id"] }

    val ranked =
        candidates.sortedWith(
            compareByDescending<Map<String, Any?>> { it["rank"] as Int }.thenByDescending { (it["weight"] as? Number)?.toDouble() ?: 1.0 },
        )
    val edges = truncateByToken(ranked, queryParam.maxTokenForGlobalContext, field = "description")

    val entityIds =
        edges
            .flatMap { e ->
                listOfNotNull(
                    e["src_id"]?.toString(),
                    e["tgt_id"]?.toString(),
                )
            }.distinct()
    val endpoints =
        entityIds.mapNotNull { name ->
            val node = knowledgeGraphInst.getNode(name)
            val degree = degree(name)
            node?.let {
                mapOf(
                    "entity_name" to name,
                    "entity_type" to (it["entity_type"] ?: "UNKNOWN"),
                    "description" to (it["description"] ?: ""),
                    "rank" to degree,
                    "source_id" to (it["source_id"] ?: ""),
                )
            }
        }

    val nodeDatas = truncateByToken(endpoints, queryParam.maxTokenForLocalContext, field = "description")
    val textUnits = readSources(edges.flatMap(::sourceIds).distinct(), queryParam, loadChunks)

    val entities =
        ContextTable(
            "high-level entity information",
            listOf("id", "entity", "type", "description", "rank"),
            nodeDatas.mapIndexed { idx, n ->
                listOf(
                    idx.toString(),
                    n["entity_name"].toString(),
                    n["entity_type"].toString(),
                    n["description"].toString(),
                    n["rank"].toString(),
                )
            },
        )

    val relations =
        ContextTable(
            "high-level relationship information",
            listOf("id", "source", "target", "description", "keywords", "weight", "rank"),
            edges.mapIndexed { idx, e ->
                listOf(
                    idx.toString(),
                    e["src_id"].toString(),
                    e["tgt_id"].toString(),
                    e["description"]?.toString() ?: "",
                    e["keywords"]?.toString() ?: "",
                    e["weight"]?.toString() ?: "1.0",
                    e["rank"].toString(),
                )
            },
        )

    return ContextSection("global", entities, relations, textUnits)
}
