package com.youtu.graphrag.shared.retriever

import com.youtu.graphrag.shared.config.ConfigManager
import com.youtu.graphrag.shared.graph.DatasetArtifacts
import com.youtu.graphrag.shared.graph.GraphRelationship
import com.youtu.graphrag.shared.retriever.nlp.AnonymousEntities
import com.youtu.graphrag.shared.retriever.nlp.QueryNlp
import com.youtu.graphrag.shared.retriever.nlp.QueryNlpFactory
import com.youtu.graphrag.shared.retriever.nlp.analyzeQuestion
import io.github.oshai.kotlinlogging.KotlinLogging
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.sync.Semaphore
import kotlinx.coroutines.sync.withPermit
import kotlinx.coroutines.withTimeoutOrNull
import tools.jackson.core.type.TypeReference
import tools.jackson.databind.ObjectMapper
import tools.jackson.module.kotlin.jacksonObjectMapper
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.StandardCopyOption
import java.security.MessageDigest
import java.util.HexFormat
import java.util.Locale
import java.util.concurrent.ConcurrentHashMap
import kotlin.io.path.createDirectories
import kotlin.io.path.exists
import kotlin.io.path.readLines

private data class NodeKey(
    val label: String,
    val name: String,
    val communityId: String = "",
)

private val NON_DISPLAY_PROPERTIES = setOf("name", "description", "properties", "label", "chunk id", "level")

private data class TripleRecord(
    val source: String,
    val relation: String,
    val target: String,
    val sourceLabel: String,
    val targetLabel: String,
    val sourceProperties: Map<String, String>,
    val targetProperties: Map<String, String>,
) {
    val sourceKey = NodeKey(sourceLabel, source, sourceProperties["community_id"].orEmpty())
    val targetKey = NodeKey(targetLabel, target, targetProperties["community_id"].orEmpty())

    val serialized: String
        get() = "[\"${escape(source)}\", \"${escape(relation)}\", \"${escape(target)}\"]"

    val relevanceText: String
        get() =
            listOf(source, sourceProperties["description"].orEmpty(), relation, target, targetProperties["description"].orEmpty())
                .filter { it.isNotBlank() }
                .joinToString(" ")

    val contextFormat: String
        get() = "(${formatEndpoint(source, sourceProperties)}, $relation, ${formatEndpoint(target, targetProperties)})"

    private fun formatEndpoint(
        name: String,
        props: Map<String, String>,
    ): String {
        val text = listOf(name, props["description"].orEmpty()).filter { it.isNotBlank() }.joinToString(" ")
        val attributes = props.entries.filter { it.key !in NON_DISPLAY_PROPERTIES }
        if (attributes.isEmpty()) return text
        return text + attributes.joinToString(prefix = " [", postfix = "]") { (key, value) -> "$key: $value" }
    }

    val searchableText: String
        get() =
            buildString {
                append(source)
                append(' ')
                append(relation)
                append(' ')
                append(target)
                append(' ')
                append(sourceLabel)
                append(' ')
                append(targetLabel)
                append(' ')
                append(sourceProperties.values.joinToString(" "))
                append(' ')
                append(targetProperties.values.joinToString(" "))
            }

    val chunkIds: Set<String>
        get() =
            setOfNotNull(
                sourceProperties["chunk id"]?.takeIf { it.isNotBlank() },
                targetProperties["chunk id"]?.takeIf { it.isNotBlank() },
            )

    private fun escape(value: String): String = value.replace("\"", "\\\"")
}

private data class RetrievalChunk(
    val id: String,
    val text: String,
)

enum class IrcotPromptSource {
    BACKEND,
    MAIN,
}

private data class ChunkRanking(
    val chunkId: String,
    val score: Double,
)

private data class ScoredTriple(
    val record: TripleRecord,
    val score: Double,
    val ordinal: Int,
)

private data class StrategyScore<T>(
    val strategy: String,
    val scores: Map<T, Double>,
)

private data class EmbeddingCacheFile(
    val modelTag: String,
    val dimensions: Int,
    val vectors: Map<String, List<Float>> = emptyMap(),
    val inputHashes: Map<String, String> = emptyMap(),
)

class KTRetriever private constructor(
    private val datasetName: String,
    private val graphPath: String,
    private val recallPaths: Int,
    private val schemaPath: String,
    private val topK: Int,
    private val mode: String,
    private val config: ConfigManager,
    private val rootDir: Path,
    private val tripleRecords: List<TripleRecord>,
    private val adjacencyByNode: Map<NodeKey, List<TripleRecord>>,
    private val nodeIndex: Lazy<SemanticVectorIndex<NodeKey>>,
    private val nodeOrdinals: Map<NodeKey, Int>,
    private val tripleVectorIndex: SemanticVectorIndex<TripleRecord>?,
    private val tripleOrdinalByRecord: Map<TripleRecord, Int>,
    private val chunkRecords: List<RetrievalChunk>,
    private val chunkVectorIndex: SemanticVectorIndex<RetrievalChunk>?,
    private val chunkById: Map<String, String>,
    private val vectorStrategyTag: String,
    private val queryNlp: QueryNlp,
    private val embedder: TextEmbedder,
    private val chunkVectors: Map<RetrievalChunk, FloatArray>,
) {
    private val relevanceVectors = ConcurrentHashMap<String, FloatArray>()
    private val logger = KotlinLogging.logger {}
    private val mapper = jacksonObjectMapper()

    companion object {
        private val logger = KotlinLogging.logger {}
        private val mapper = jacksonObjectMapper()
        private val EXCLUDED_OUTPUT_RELATIONS = setOf("represented_by", "kw_filter_by")
        private val BONUS_RELATIONS = setOf("is", "was", "has", "had", "contains", "located", "born", "died")
        private val COMMUNITY_RELATIONS = setOf("member_of", "keyword_of", "represented_by", "kw_filter_by")

        fun createAndBuild(
            datasetName: String,
            graphPath: String,
            recallPaths: Int,
            schemaPath: String,
            topK: Int,
            mode: String,
            config: ConfigManager,
            rootDir: Path = Path.of("."),
        ): KTRetriever {
            require(datasetName.isNotBlank() && graphPath.isNotBlank() && schemaPath.isNotBlank()) {
                "datasetName, graphPath, and schemaPath must be non-blank"
            }
            require(topK >= 0) { "topK must be >= 0, but was $topK" }

            config.createOutputDirectories()

            val embedder = RetrieverEmbedderFactory.fromConfig(config = config)
            val builder = IndexBuilder(datasetName, config, rootDir, embedder)
            val queryNlp = QueryNlpFactory.create(config = config, rootDir = rootDir)

            val resolvedGraphPath = builder.resolvePath(graphPath)
            val (triples, chunks) =
                DatasetArtifacts.read(resolvedGraphPath) {
                    builder.loadTriples(resolvedGraphPath) to
                        builder.loadChunks(builder.resolvePath("${config.output.chunksDir}/$datasetName.txt"))
                }
            val adjacency = builder.buildAdjacency(triples)
            val nodeOrdinals = adjacency.keys.withIndex().associate { it.value to it.index }
            val nodeIndex =
                lazy {
                    builder.buildSemanticIndex(adjacency.keys.toList(), textSelector = { node ->
                        val first = adjacency.getValue(node).first()
                        val props = if (first.sourceKey == node) first.sourceProperties else first.targetProperties
                        listOf(node.name, props["description"].orEmpty()).joinToString(" ").trim()
                    }, embedder = embedder)
                }
            val tripleOrdinal = triples.withIndex().associate { (index, record) -> record to index }
            val chunkRecords = chunks.entries.map { (chunkId, text) -> RetrievalChunk(id = chunkId, text = text) }

            val tripleVectors = builder.prepareTripleVectors(triples, embedder)
            val chunkVectors = builder.prepareChunkVectors(chunkRecords, embedder)

            val tripleIndex =
                builder.buildSemanticIndex(
                    items = triples,
                    textSelector = { record -> record.searchableText },
                    vectorSelector = { record -> tripleVectors[record] ?: embedder.embed(record.searchableText) },
                    embedder = embedder,
                )
            val chunkIndex =
                builder.buildSemanticIndex(
                    items = chunkRecords,
                    textSelector = { chunk -> chunk.text },
                    vectorSelector = { chunk -> chunkVectors[chunk] ?: embedder.embed(chunk.text) },
                    embedder = embedder,
                )
            val strategyTag = tripleIndex.strategyTag

            logger.info {
                "Built retrieval indices for '$datasetName' with ${triples.size} triples and ${chunks.size} chunks"
            }

            return KTRetriever(
                datasetName = datasetName,
                graphPath = graphPath,
                recallPaths = recallPaths,
                schemaPath = schemaPath,
                topK = topK,
                mode = mode,
                config = config,
                rootDir = rootDir,
                tripleRecords = triples,
                adjacencyByNode = adjacency,
                nodeIndex = nodeIndex,
                nodeOrdinals = nodeOrdinals,
                tripleVectorIndex = tripleIndex,
                tripleOrdinalByRecord = tripleOrdinal,
                chunkRecords = chunkRecords,
                chunkVectorIndex = chunkIndex,
                chunkById = chunks,
                vectorStrategyTag = strategyTag,
                queryNlp = queryNlp,
                embedder = embedder,
                chunkVectors = chunkVectors,
            )
        }
    }

    fun processRetrievalResults(
        question: String,
        involvedTypes: Map<String, List<String>> = emptyMap(),
    ): Pair<Map<String, Any>, Double> {
        val startNs = System.nanoTime()
        val normalizedTopK = topK
        val vectorSearchK =
            config.retrieval.faiss.searchK
                .coerceAtLeast(normalizedTopK)
        val vectorEnabled = config.retrieval.enableReranking
        val nlpAnalysis = queryNlp.analyzeQuestion(question)
        val enhancedQuestion =
            if (config.retrieval.enableQueryEnhancement) {
                nlpAnalysis.enhancedQuestion(question)
            } else {
                question
            }
        val strategyConfig = config.retrieval.strategy
        val enabledStrategies = strategyConfig.enabled.map { it.lowercase(Locale.ROOT) }.toSet()
        val normalizedQuestionKeywords =
            nlpAnalysis
                .normalizedKeywordSet()
                .ifEmpty { tokenize(question) }
        val typeFilteredTriples = filterTriplesByInvolvedTypes(tripleRecords, involvedTypes)
        val retrievalPool = typeFilteredTriples.ifEmpty { tripleRecords }

        val questionVector =
            lazy {
                try {
                    unitVector(embedder.embed(question))
                } catch (error: RuntimeException) {
                    if (error is CancellationException) throw error
                    logger.warn(error) { "Could not embed the question for reranking" }
                    null
                }
            }
        val entityRoute = "semantic_entity" in enabledStrategies
        val tripleStrategies =
            executeStrategies(
                strategyDefinitions =
                    listOf(
                        "lexical_triple" to {
                            retrievalPool.associateWith { record ->
                                keywordMatchCount(record.searchableText, normalizedQuestionKeywords).toDouble()
                            }
                        },
                        "semantic_triple" to {
                            if (!vectorEnabled || (entityRoute && recallPaths == 1)) {
                                emptyMap()
                            } else {
                                vectorSearchScoresForTriples(
                                    question = enhancedQuestion,
                                    searchLimit = vectorSearchK,
                                    allowedTriples = if (entityRoute && recallPaths > 1) tripleRecords else retrievalPool,
                                )
                            }
                        },
                        "semantic_entity" to {
                            entityScores(
                                enhancedQuestion,
                                normalizedTopK,
                                retrievalPool,
                                normalizeFilters(involvedTypes["nodes"]),
                                questionVector,
                            )
                        },
                        "path_expand" to {
                            if (!config.retrieval.enableHighRecall) {
                                emptyMap()
                            } else {
                                val seeds = rankedItems(retrievalPool, normalizedQuestionKeywords, vectorSearchK) { it.searchableText }
                                pathScores(seeds, retrievalPool, normalizedQuestionKeywords)
                            }
                        },
                        "community_triple" to {
                            communityScores(enhancedQuestion, normalizedQuestionKeywords, retrievalPool, normalizedTopK)
                        },
                    ),
                enabledStrategies = enabledStrategies,
                enableParallel = strategyConfig.enableParallel,
                timeoutMs = strategyConfig.timeoutMs,
                maxConcurrency = strategyConfig.maxConcurrency,
            )
        val fusedTripleScores = fuseScores(tripleStrategies, strategyConfig.weights)
        val selectedTripleRankings =
            fusedTripleScores.entries
                .map { (record, fused) ->
                    ScoredTriple(
                        record = record,
                        score = fused,
                        ordinal = tripleOrdinalByRecord[record] ?: Int.MAX_VALUE,
                    )
                }.sortedWith(
                    compareByDescending<ScoredTriple> { value -> value.score }
                        .thenBy { value -> value.ordinal },
                ).filterNot { it.record.relation.lowercase(Locale.ROOT) in EXCLUDED_OUTPUT_RELATIONS }
                .take(normalizedTopK)

        val selectedTripleFormatted = selectedTripleRankings.map { formatTripleWithScore(it.record, it.score) }

        val chunkIdsFromTriples =
            linkedSetOf<String>().apply {
                selectedTripleRankings.forEach { ranking ->
                    val record = ranking.record
                    record.chunkIds.forEach { chunkId ->
                        if (chunkId in chunkById) {
                            add(chunkId)
                        }
                    }
                }
            }

        val chunkVectorRankings =
            run {
                val bridgeChunkScores =
                    selectedTripleRankings
                        .flatMap { ranking ->
                            ranking.record.chunkIds.map { chunkId -> chunkId to ranking.score }
                        }.groupBy(keySelector = { pair -> pair.first }, valueTransform = { pair -> pair.second })
                        .mapValues { (_, values) -> values.sum() }
                val chunkStrategies =
                    executeStrategies(
                        strategyDefinitions =
                            listOf(
                                "lexical_chunk" to {
                                    chunkRecords.associate { chunk ->
                                        chunk.id to keywordMatchCount(chunk.text, normalizedQuestionKeywords).toDouble()
                                    }
                                },
                                "semantic_chunk" to {
                                    if (!vectorEnabled) {
                                        emptyMap()
                                    } else {
                                        chunkVectorIndex
                                            ?.search(enhancedQuestion, vectorSearchK)
                                            .orEmpty()
                                            .associate { hit ->
                                                val raw = chunkVectors[hit.item]
                                                val vector = questionVector.value
                                                val score =
                                                    if (raw == null || vector == null) {
                                                        hit.score
                                                    } else {
                                                        val cosine = vectorCosineSimilarity(vector, unitVector(raw))
                                                        (hit.score + cosine.coerceAtLeast(0.0)) / 2.0
                                                    }
                                                hit.item.id to score
                                            }
                                    }
                                },
                                "triple_chunk_bridge" to {
                                    bridgeChunkScores
                                },
                            ),
                        enabledStrategies = enabledStrategies,
                        enableParallel = strategyConfig.enableParallel,
                        timeoutMs = strategyConfig.timeoutMs,
                        maxConcurrency = strategyConfig.maxConcurrency,
                    )

                val fusedChunkScores = fuseScores(chunkStrategies, strategyConfig.weights)
                fusedChunkScores.entries
                    .filter { (chunkId, _) -> chunkId in chunkById }
                    .sortedWith(
                        compareByDescending<Map.Entry<String, Double>> { entry -> entry.value }
                            .thenBy { entry -> entry.key },
                    ).take(normalizedTopK)
                    .map { entry -> ChunkRanking(chunkId = entry.key, score = entry.value) }
            }

        val chunkRetrievalIds =
            linkedSetOf<String>().apply {
                chunkVectorRankings.forEach { ranking ->
                    if (ranking.chunkId in chunkById) {
                        add(ranking.chunkId)
                    }
                }
            }

        val allChunkIds =
            linkedSetOf<String>().apply {
                addAll(chunkRetrievalIds)
                addAll(chunkIdsFromTriples)
            }
        val chunkIdList = allChunkIds.toList()
        val chunkContents =
            chunkIdList.map { chunkId ->
                chunkById[chunkId].orEmpty()
            }
        val chunkRetrievalResults =
            chunkVectorRankings.map { ranking ->
                val content = chunkById[ranking.chunkId].orEmpty()
                val preview = content.take(200) + if (content.length > 200) "..." else ""
                val formattedScore = String.format(Locale.US, "%.3f", ranking.score)
                "[Chunk ${ranking.chunkId}] $preview [score: $formattedScore]"
            }

        val retrievalTime = (System.nanoTime() - startNs).toDouble() / 1_000_000_000.0
        logger.info { "retrieval time: ${String.format(Locale.US, "%.4f", retrievalTime)}" }

        val retrievalResults =
            mapOf(
                "triples" to selectedTripleFormatted,
                "chunk_ids" to chunkIdList,
                "chunk_contents" to chunkContents,
                "chunk_retrieval_results" to chunkRetrievalResults,
            )

        return retrievalResults to retrievalTime
    }

    fun enhanceQuery(question: String): String = queryNlp.analyzeQuestion(question).enhancedQuestion(question)

    fun extractQueryEntities(question: String): List<String> = queryNlp.analyzeQuestion(question).entities

    fun extractQueryKeywords(question: String): List<String> = queryNlp.analyzeQuestion(question).normalizedKeywordSet().toList()

    fun buildKnowledgeContext(
        triples: List<String>,
        chunks: List<String>,
        tripleLimit: Int = 20,
        chunkLimit: Int = 10,
        promptSource: IrcotPromptSource = IrcotPromptSource.MAIN,
        final: Boolean = false,
        emptyRetrieval: Boolean = false,
    ): String {
        val backend = promptSource == IrcotPromptSource.BACKEND
        val prefix = if (final) "Final " else ""
        val empty = emptyRetrieval && !backend
        val facts = if (empty) "No relevant information found" else triples.take(tripleLimit).joinToString("\n")
        val passages = chunks.take(chunkLimit)
        val text =
            when {
                empty -> "No relevant chunks found"
                backend -> passages.mapIndexed { index, passage -> "[Chunk ${index + 1}] $passage" }.joinToString("\n---\n")
                else -> passages.joinToString("\n")
            }
        return "=== ${prefix}Triples ===\n$facts\n=== ${prefix}Chunks ===\n$text"
    }

    fun generatePrompt(
        question: String,
        context: String,
    ): String {
        val configured = config.prompts["retrieval"].orEmpty()
        val type =
            when (datasetName.lowercase(Locale.ROOT)) {
                "novel", "novel_chs" -> if (!configured["novel_chs"].isNullOrBlank()) "novel_chs" else "novel"
                "novel_eng" -> "novel_eng"
                else -> "general"
            }
        val variables = mapOf("question" to question, "context" to context)
        if (!configured[type].isNullOrBlank()) return config.getPromptFormatted("retrieval", type, variables)
        val fallback =
            when (type) {
                "novel" -> {
                    """
                你是小说知识助手，你的任务是根据提供的小说知识库回答问题。
                1. 如果知识库中的信息不足以回答问题，请根据你的推理和知识回答。
                2. 回答要简洁明了。
                3. 对于事实性问题，提供具体的事实或人物名称。
                4. 对于时间性问题，提供具体的时间、年份或时间段。
                问题：{question}
                相关知识：{context}
                答案（简洁明了）：
                """
                }

                "novel_eng" -> {
                    """
                You are a novel knowledge assistant. Your task is to answer the question based on the provided novel knowledge context.
                1. If the knowledge is insufficient, answer the question based on your own knowledge.
                2. Be precise and concise in your answer.
                3. For factual questions, provide the specific fact or entity name
                4. For temporal questions, provide the specific date, year, or time period

                Question: {question}

                Knowledge Context:
                {context}

                Answer (be specific and direct):
                """
                }

                else -> {
                    """
                You are an expert knowledge assistant. Your task is to answer the question based on the provided knowledge context.

                1. Use ONLY the information from the provided knowledge context and try your best to answer the question.
                2. If the knowledge is insufficient, reject to answer the question.
                3. Be precise and concise in your answer
                4. For factual questions, provide the specific fact or entity name
                5. For temporal questions, provide the specific date, year, or time period

                Question: {question}

                Knowledge Context:
                {context}

                Answer (be specific and direct):
                """
                }
            }
        return config.renderPrompt(fallback.trimIndent(), variables, "retrieval.$type")
    }

    fun generateIrcotPrompt(
        currentQuery: String,
        context: String,
        previousThoughts: String,
        step: Int,
        originalQuestion: String = currentQuery,
        promptSource: IrcotPromptSource = IrcotPromptSource.BACKEND,
    ): String {
        val promptCandidates =
            when (promptSource) {
                IrcotPromptSource.BACKEND -> listOf("ircot_backend", "ircot")
                IrcotPromptSource.MAIN -> listOf("ircot_main")
            }
        val variables =
            mapOf(
                "current_query" to currentQuery,
                "current_iteration_query" to currentQuery,
                "original_question" to originalQuestion,
                "context" to context,
                "previous_thoughts" to previousThoughts,
                "step" to step,
            )

        val type = promptCandidates.firstOrNull { config.prompts["retrieval"]?.containsKey(it) == true }
        if (type != null) return config.getPromptFormatted("retrieval", type, variables)

        return config.renderPrompt(inlineFallbackIrcotPrompt(promptSource), variables, "retrieval.ircot")
    }

    private fun inlineFallbackIrcotPrompt(promptSource: IrcotPromptSource): String =
        when (promptSource) {
            IrcotPromptSource.MAIN -> {
                """
                You are an expert knowledge assistant using iterative retrieval with chain-of-thought reasoning.

                Current Question: {current_query}

                Available Knowledge Context:
                {context}

                Previous Thoughts: {previous_thoughts}

                Step {step}: Please think step by step about what additional information you need to answer the question completely and accurately.

                Instructions:
                1. Analyze the current knowledge context and the question
                2. Consider the initial analysis from noagent mode (if available in previous thoughts)
                3. Think about what information might be missing or unclear
                4. If you have enough information to answer, in the end of your response, write "So the answer is:" followed by your final answer
                5. If you need more information, in the end of your response, write a specific query begin with "The new query is:" to retrieve additional relevant information
                6. Be specific and focused in your reasoning
                7. Build upon the initial analysis to provide deeper insights

                Your reasoning:
                """.trimIndent()
            }

            IrcotPromptSource.BACKEND -> {
                """
                You are an expert knowledge assistant using iterative retrieval with chain-of-thought reasoning.
                Current Question: {original_question}
                Current Iteration Query: {current_query}
                Knowledge Context:
                {context}
                Previous Thoughts: {previous_thoughts}
                Instructions:
                1. If enough info answer with: So the answer is: <answer>
                2. Else propose new query with: The new query is: <query>
                Your reasoning:
                """.trimIndent()
            }
        }

    private fun <T> executeStrategies(
        strategyDefinitions: List<Pair<String, () -> Map<T, Double>>>,
        enabledStrategies: Set<String>,
        enableParallel: Boolean,
        timeoutMs: Long,
        maxConcurrency: Int,
    ): List<StrategyScore<T>> {
        val active =
            strategyDefinitions.filter { (strategyName, _) ->
                strategyName.lowercase(Locale.ROOT) in enabledStrategies
            }
        if (active.isEmpty()) {
            return emptyList()
        }

        return if (!enableParallel || active.size == 1) {
            active.map { (strategyName, strategyFn) ->
                val scores =
                    runCatching { strategyFn() }
                        .getOrElse { error ->
                            if (error is CancellationException) throw error
                            logger.warn(error) { "Retriever strategy '$strategyName' failed in sequential mode." }
                            emptyMap()
                        }
                StrategyScore(strategy = strategyName, scores = scores)
            }
        } else {
            runBlocking {
                val semaphore = Semaphore(maxConcurrency.coerceAtLeast(1))
                active
                    .map { (strategyName, strategyFn) ->
                        async(Dispatchers.IO) {
                            semaphore.withPermit {
                                val scores =
                                    withTimeoutOrNull(timeoutMs) {
                                        runCatching { strategyFn() }
                                            .getOrElse { error ->
                                                if (error is CancellationException) throw error
                                                logger.warn(error) { "Retriever strategy '$strategyName' failed." }
                                                emptyMap()
                                            }
                                    } ?: run {
                                        logger.warn {
                                            "Retriever strategy '$strategyName' timed out after ${timeoutMs}ms."
                                        }
                                        emptyMap()
                                    }
                                StrategyScore(strategy = strategyName, scores = scores)
                            }
                        }
                    }.awaitAll()
            }
        }
    }

    private fun <T> fuseScores(
        strategyScores: List<StrategyScore<T>>,
        weights: Map<String, Double>,
    ): Map<T, Double> {
        val scores = linkedMapOf<T, Double>()
        val semanticTriples = linkedMapOf<T, Double>()
        for ((strategy, candidates) in strategyScores) {
            val weight = weights[strategy] ?: 1.0
            if (weight <= 0.0) continue
            val tripleRoute = strategy == "semantic_entity" || strategy == "semantic_triple"
            val calibrated = if (tripleRoute || strategy == "semantic_chunk") candidates else normalizeScores(candidates)
            for ((item, relevance) in calibrated) {
                if (!relevance.isFinite()) continue
                val score = relevance * weight
                if (tripleRoute) semanticTriples.merge(item, score, ::maxOf) else scores.merge(item, score, Double::plus)
            }
        }
        for ((item, score) in semanticTriples) scores.merge(item, score, Double::plus)
        return scores
    }

    private fun <T> normalizeScores(scores: Map<T, Double>): Map<T, Double> {
        if (scores.isEmpty()) {
            return emptyMap()
        }
        val positives = scores.filterValues { value -> value.isFinite() && value > 0.0 }
        if (positives.isEmpty()) {
            return emptyMap()
        }
        val maxScore = positives.values.maxOrNull() ?: return emptyMap()
        if (maxScore <= 0.0) {
            return emptyMap()
        }
        return positives.mapValues { (_, value) -> value / maxScore }
    }

    private fun filterTriplesByInvolvedTypes(
        records: List<TripleRecord>,
        involvedTypes: Map<String, List<String>>,
    ): List<TripleRecord> {
        val nodeFilters = normalizeFilters(involvedTypes["nodes"])
        val relationFilters = normalizeFilters(involvedTypes["relations"])
        val attributeFilters = normalizeFilters(involvedTypes["attributes"])
        if (nodeFilters.isEmpty() && relationFilters.isEmpty() && attributeFilters.isEmpty()) {
            return records
        }

        return records.filter { record ->
            val nodeMatch =
                nodeFilters.isNotEmpty() && matchesNodeFilter(record, nodeFilters)
            val relationMatch =
                relationFilters.isNotEmpty() &&
                    record.relation.trim().lowercase(Locale.ROOT) in relationFilters
            val attributeMatch =
                attributeFilters.isNotEmpty() && matchesAttributeFilter(record, attributeFilters)

            nodeMatch || relationMatch || attributeMatch
        }
    }

    private fun matchesNodeFilter(
        record: TripleRecord,
        nodeFilters: Set<String>,
    ): Boolean =
        matchesNode(record.sourceLabel, record.sourceProperties, nodeFilters) ||
            matchesNode(record.targetLabel, record.targetProperties, nodeFilters)

    private fun matchesNode(
        label: String,
        properties: Map<String, String>,
        filters: Set<String>,
    ): Boolean {
        val type = properties["schema_type"].orEmpty().trim().lowercase(Locale.ROOT)
        if (type.isNotEmpty()) return type in filters
        return label.equals("entity", ignoreCase = true) || label.lowercase(Locale.ROOT) in filters
    }

    private fun isEntity(node: NodeKey): Boolean = node.label.lowercase(Locale.ROOT) !in setOf("attribute", "keyword", "community")

    private fun entityScores(
        query: String,
        limit: Int,
        pool: List<TripleRecord>,
        types: Set<String>,
        questionVector: Lazy<FloatArray?>,
    ): Map<TripleRecord, Double> {
        if (!config.retrieval.enableReranking) return emptyMap()
        val all = linkedSetOf<NodeKey>()
        val typed = linkedSetOf<NodeKey>()

        fun collect(
            node: NodeKey,
            props: Map<String, String>,
        ) {
            if (!isEntity(node)) return
            all.add(node)
            if (types.isNotEmpty() && matchesNode(node.label, props, types)) typed.add(node)
        }
        for (edge in pool) {
            if (edge.relation in EXCLUDED_OUTPUT_RELATIONS) continue
            collect(edge.sourceKey, edge.sourceProperties)
            collect(edge.targetKey, edge.targetProperties)
        }
        val hits = nodeHits(query, limit, typed.ifEmpty { all })
        if (hits.isEmpty()) return emptyMap()
        val queryVector = questionVector.value ?: return emptyMap()
        val scores = linkedMapOf<TripleRecord, Double>()
        for (edge in pool) {
            if (edge.relation in EXCLUDED_OUTPUT_RELATIONS || (edge.sourceKey !in hits && edge.targetKey !in hits)) continue
            val vector =
                try {
                    relevanceVectors.computeIfAbsent(edge.relevanceText) { unitVector(embedder.embed(it)) }
                } catch (error: RuntimeException) {
                    if (error is CancellationException) throw error
                    logger.warn(error) { "Could not embed a candidate triple for reranking" }
                    continue
                }
            val bonus = if (edge.relation.lowercase(Locale.ROOT) in BONUS_RELATIONS) 0.1 else 0.0
            val relevance = vectorCosineSimilarity(queryVector, vector) + bonus
            if (relevance > 0.05) scores[edge] = relevance
        }
        return scores
    }

    private fun nodeHits(
        query: String,
        limit: Int,
        nodes: Set<NodeKey>,
    ): Map<NodeKey, Double> {
        if (!config.retrieval.enableReranking || nodes.isEmpty() || limit <= 0) return emptyMap()
        return nodeIndex.value.search(query, limit, nodes.mapTo(mutableSetOf()) { nodeOrdinals.getValue(it) }).associate {
            it.item to
                it.score
        }
    }

    private fun communityScores(
        query: String,
        keywords: Set<String>,
        pool: List<TripleRecord>,
        limit: Int,
    ): Map<TripleRecord, Double> {
        val memberships = tripleRecords.filter { it.relation == "member_of" && it.targetLabel == "community" }
        val communities = memberships.mapTo(linkedSetOf()) { it.targetKey }
        val semantic = nodeHits(query, limit, communities)
        val scores =
            communities
                .associateWith { node ->
                    val edge = adjacencyByNode.getValue(node).first { it.targetKey == node }
                    keywordMatchCount(node.name + " " + edge.targetProperties["description"].orEmpty(), keywords) + (semantic[node] ?: 0.0)
                }.entries
                .filter { it.value > 0 }
                .sortedByDescending { it.value }
                .take(limit)
                .associate { it.key to it.value }
        val memberScores = mutableMapOf<NodeKey, Double>()
        for (edge in memberships) {
            val score = scores[edge.targetKey] ?: continue
            memberScores.merge(edge.sourceKey, score, ::maxOf)
        }
        return pool.associateWith { edge ->
            if (edge.relation in COMMUNITY_RELATIONS) {
                scores[edge.targetKey] ?: 0.0
            } else {
                maxOf(memberScores[edge.sourceKey] ?: 0.0, memberScores[edge.targetKey] ?: 0.0)
            }
        }
    }

    private fun matchesAttributeFilter(
        record: TripleRecord,
        attributeFilters: Set<String>,
    ): Boolean {
        if (record.relation != "has_attribute") return false
        return record.target
            .substringBefore(':')
            .trim()
            .lowercase(Locale.ROOT) in attributeFilters
    }

    private fun pathScores(
        seeds: List<TripleRecord>,
        pool: List<TripleRecord>,
        keywords: Set<String>,
    ): Map<TripleRecord, Double> {
        val scores = seeds.associateWithTo(linkedMapOf()) { 1.0 }
        if (seeds.isEmpty()) return scores
        val allowed = pool.toHashSet()
        val depthLimit = recallPaths.coerceIn(1, adjacencyByNode.size)
        val anchors =
            seeds
                .flatMap { listOf(it.sourceKey, it.targetKey) }
                .filterTo(hashSetOf()) { keywordMatchCount(it.name, keywords) > 0 }
        // Explore directed paths from matching seeds. Give a complete path between two
        // query entities priority over a branch that only mentions one of them.
        for ((origin, firstEdges) in seeds.groupBy { it.sourceKey }) {
            val stack = ArrayDeque<List<TripleRecord>>()
            firstEdges.asReversed().forEach { stack.addLast(listOf(it)) }
            val bestDepth = mutableMapOf(origin to 0)
            while (stack.isNotEmpty()) {
                val path = stack.removeLast()
                val end = path.last().targetKey
                if (end == origin) continue
                if (origin in anchors && end in anchors) {
                    val score = 1.0 + 1.0 / path.size
                    path.forEach { scores.merge(it, score, ::maxOf) }
                }
                if (path.size >= depthLimit || path.size >= (bestDepth[end] ?: Int.MAX_VALUE)) continue
                bestDepth[end] = path.size
                for (edge in adjacencyByNode[end].orEmpty().asReversed()) {
                    if (edge !in allowed || edge.sourceKey != end || edge.targetKey == end) continue
                    if (path.any { it.sourceKey == edge.targetKey }) continue
                    scores.putIfAbsent(edge, 0.6)
                    stack.addLast(path + edge)
                }
            }
        }
        return scores
    }

    private fun vectorSearchScoresForTriples(
        question: String,
        searchLimit: Int,
        allowedTriples: List<TripleRecord>,
    ): Map<TripleRecord, Double> {
        val eligibleOrdinals =
            allowedTriples
                .asSequence()
                .filterNot { it.relation.lowercase(Locale.ROOT) in EXCLUDED_OUTPUT_RELATIONS }
                .mapTo(mutableSetOf()) { tripleOrdinalByRecord.getValue(it) }
        val filter = eligibleOrdinals.takeUnless { it.size == tripleRecords.size }
        return tripleVectorIndex
            ?.search(question, searchLimit, filter)
            .orEmpty()
            .associate { hit -> hit.item to hit.score }
    }

    private fun formatTripleWithScore(
        triple: TripleRecord,
        score: Double,
    ): String {
        val formattedScore = String.format(Locale.US, "%.3f", score)
        return "${triple.contextFormat} [score: $formattedScore]"
    }

    private fun keywordMatchCount(
        text: String,
        questionKeywords: Set<String>,
    ): Int = AnonymousEntities.matchCount(text, questionKeywords)

    private fun normalizeFilters(rawValues: List<String>?): Set<String> =
        rawValues
            .orEmpty()
            .asSequence()
            .map { value -> value.trim().lowercase() }
            .filter { value -> value.isNotBlank() }
            .toSet()

    private fun tokenize(input: String): Set<String> {
        val tokenRegex = Regex("[\\p{L}\\p{N}_]{2,}")
        return tokenRegex.findAll(input.lowercase()).map { it.value }.toSet()
    }

    private fun <T> rankedItems(
        items: List<T>,
        questionKeywords: Set<String>,
        topLimit: Int,
        textSelector: (T) -> String = { it.toString() },
    ): List<T> {
        if (items.isEmpty()) {
            return emptyList()
        }

        val scored =
            items.mapIndexed { index, item ->
                val text = textSelector(item).lowercase()
                val score = keywordMatchCount(text, questionKeywords)
                Triple(item, score, index)
            }

        val sorted =
            scored.sortedWith(
                compareByDescending<Triple<T, Int, Int>> { it.second }
                    .thenBy { it.third },
            )

        return sorted
            .asSequence()
            .takeWhile { it.second > 0 }
            .take(topLimit)
            .map { it.first }
            .toList()
    }

    private fun resolvePath(path: String): Path {
        val candidate = Path.of(path)
        return if (candidate.isAbsolute) candidate else rootDir.resolve(candidate)
    }
}

private class IndexBuilder(
    private val datasetName: String,
    private val config: ConfigManager,
    private val rootDir: Path,
    private val embedder: TextEmbedder,
) {
    private val logger = KotlinLogging.logger {}
    private val mapper = jacksonObjectMapper()
    private val cacheModelTag = embedder.modelTag
    private val tripleCacheFileName = "triple_embedding_cache.json"
    private val chunkCacheFileName = "chunk_embedding_cache.json"
    private val tripleCacheNpzFileName = "triple_embedding_cache.npz"
    private val chunkCacheNpzFileName = "chunk_embedding_cache.npz"

    fun loadTriples(graphFile: Path): List<TripleRecord> {
        if (!graphFile.exists()) {
            return emptyList()
        }

        val relationships =
            runCatching {
                mapper.readValue(graphFile.toFile(), object : TypeReference<List<GraphRelationship>>() {})
            }.getOrElse { error ->
                logger.warn(error) { "Failed to load graph relationships from $graphFile" }
                emptyList()
            }

        return relationships.map { relationship ->
            val source =
                relationship.startNode.properties["name"]
                    ?.toString()
                    ?.takeIf { value -> value.isNotBlank() }
                    ?: relationship.startNode.label
            val target =
                relationship.endNode.properties["name"]
                    ?.toString()
                    ?.takeIf { value -> value.isNotBlank() }
                    ?: relationship.endNode.label
            TripleRecord(
                source = source,
                relation = relationship.relation,
                target = target,
                sourceLabel = relationship.startNode.label,
                targetLabel = relationship.endNode.label,
                sourceProperties = relationship.startNode.properties.toStringValueMap(),
                targetProperties = relationship.endNode.properties.toStringValueMap(),
            )
        }
    }

    fun loadChunks(chunkFile: Path): Map<String, String> {
        if (!chunkFile.exists()) {
            return emptyMap()
        }

        val map = linkedMapOf<String, String>()
        chunkFile.readLines().forEach { line ->
            if (!line.startsWith("id:")) {
                return@forEach
            }

            val idPart = line.substringAfter("id:").substringBefore('\t').trim()
            if (idPart.isBlank()) {
                return@forEach
            }

            val chunkContent =
                if ("\tChunk:" in line) {
                    line.substringAfter("\tChunk:").trim()
                } else {
                    line.substringAfter("Chunk:", "").trim()
                }

            map[idPart] = chunkContent
        }

        return map
    }

    fun buildAdjacency(records: List<TripleRecord>): Map<NodeKey, List<TripleRecord>> {
        if (records.isEmpty()) {
            return emptyMap()
        }

        val adjacency = linkedMapOf<NodeKey, MutableList<TripleRecord>>()
        records.forEach { record ->
            adjacency.getOrPut(record.sourceKey) { mutableListOf() }.add(record)
            adjacency.getOrPut(record.targetKey) { mutableListOf() }.add(record)
        }
        return adjacency.mapValues { (_, value) -> value.toList() }
    }

    fun prepareTripleVectors(
        records: List<TripleRecord>,
        embedder: TextEmbedder,
    ): Map<TripleRecord, FloatArray> {
        val counts = records.groupingBy { it.serialized }.eachCount()
        return prepareVectors(records, tripleCacheFileName, tripleCacheNpzFileName, embedder, { it.searchableText }) { record, hash ->
            if (counts[record.serialized] == 1) record.serialized else "${record.serialized}#$hash"
        }
    }

    fun prepareChunkVectors(
        records: List<RetrievalChunk>,
        embedder: TextEmbedder,
    ): Map<RetrievalChunk, FloatArray> =
        prepareVectors(records, chunkCacheFileName, chunkCacheNpzFileName, embedder, { it.text }) { chunk, _ -> chunk.id }

    private fun <T> prepareVectors(
        records: List<T>,
        jsonFile: String,
        npzFile: String,
        embedder: TextEmbedder,
        textOf: (T) -> String,
        keyOf: (T, String) -> String,
    ): Map<T, FloatArray> {
        if (records.isEmpty()) return emptyMap()
        if (!config.retrieval.enableCaching) return records.associateWith { embedder.embed(textOf(it)) }
        val digest = MessageDigest.getInstance("SHA-256")
        val hashes = linkedMapOf<String, String>()
        val keys =
            records.associateWith { record ->
                val hash = HexFormat.of().formatHex(digest.digest(textOf(record).toByteArray(Charsets.UTF_8)))
                keyOf(record, hash).also { hashes[it] = hash }
            }
        val cachePath = resolveCacheFile(jsonFile)
        val npzPath = resolveCacheFile(npzFile)
        val cached = loadEmbeddingCache(cachePath, hashes)
        val stale = cached.keys - hashes.keys
        val changed = stale.isNotEmpty() || cached.keys != hashes.keys
        stale.forEach(cached::remove)
        val result = keys.mapValues { (record, key) -> cached.getOrPut(key) { embedder.embed(textOf(record)) } }
        if (changed || !npzPath.exists()) saveEmbeddingCache(cachePath, npzPath, cached, hashes)
        return result
    }

    private fun loadEmbeddingCache(
        cachePath: Path,
        hashes: Map<String, String>,
    ): MutableMap<String, FloatArray> {
        // NPZ exports have no model metadata. Only the tagged JSON is reusable as a cache.
        if (!cachePath.exists()) {
            return linkedMapOf()
        }

        val cacheFile =
            runCatching {
                mapper.readValue(cachePath.toFile(), EmbeddingCacheFile::class.java)
            }.getOrElse { error ->
                logger.warn(error) { "Failed to load embedding cache from $cachePath. Rebuilding cache entries." }
                return linkedMapOf()
            }

        if (cacheFile.modelTag != cacheModelTag || cacheFile.dimensions != embedder.dimensions) {
            logger.info {
                "Embedding cache metadata mismatch at $cachePath (modelTag='${cacheFile.modelTag}', dimensions=${cacheFile.dimensions}), rebuilding."
            }
            return linkedMapOf()
        }

        return cacheFile.vectors.entries
            .mapNotNull { (key, values) ->
                if (values.size != embedder.dimensions || (key in hashes && hashes[key] != cacheFile.inputHashes[key])) {
                    null
                } else {
                    key to values.toFloatArray()
                }
            }.toMap(linkedMapOf())
    }

    fun saveEmbeddingCache(
        cachePath: Path,
        cacheNpzPath: Path,
        vectorsByKey: Map<String, FloatArray>,
        hashes: Map<String, String>,
    ) {
        runCatching {
            cachePath.parent?.createDirectories()
            val cacheFile =
                EmbeddingCacheFile(
                    modelTag = cacheModelTag,
                    dimensions = embedder.dimensions,
                    inputHashes = hashes,
                    vectors = vectorsByKey.mapValues { (_, vector) -> vector.toList() },
                )
            replaceCacheFile(cachePath) { temp -> mapper.writerWithDefaultPrettyPrinter().writeValue(temp.toFile(), cacheFile) }
        }.onFailure { error ->
            logger.warn(error) { "Failed to persist embedding cache to $cachePath" }
        }

        runCatching {
            replaceCacheFile(cacheNpzPath) { temp ->
                NpzEmbeddingCache.write(temp, vectorsByKey, embedder.dimensions)
            }
        }.onFailure { error ->
            logger.warn(error) { "Failed to persist NPZ embedding cache to $cacheNpzPath" }
        }
    }

    private fun replaceCacheFile(
        path: Path,
        write: (Path) -> Unit,
    ) {
        val parent = path.toAbsolutePath().parent
        Files.createDirectories(parent)
        val staged = Files.createTempFile(parent, ".embedding-", ".tmp")
        try {
            write(staged)
            Files.move(staged, path, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING)
        } finally {
            Files.deleteIfExists(staged)
        }
    }

    fun resolveCacheFile(fileName: String): Path =
        resolvePath(config.retrieval.cacheDir)
            .resolve(datasetName)
            .resolve(fileName)

    fun <T> buildSemanticIndex(
        items: List<T>,
        textSelector: (T) -> String,
        vectorSelector: ((T) -> FloatArray)? = null,
        embedder: TextEmbedder,
    ): SemanticVectorIndex<T> {
        if (items.isEmpty()) {
            return LocalVectorIndex.build(
                items = items,
                embedder = embedder,
                textSelector = textSelector,
                vectorSelector = vectorSelector,
            )
        }

        return runCatching {
            LuceneAnnIndex.build(
                items = items,
                embedder = embedder,
                textSelector = textSelector,
                vectorSelector = vectorSelector,
            )
        }.getOrElse { error ->
            logger.warn(error) { "Failed to initialize Lucene ANN index. Falling back to local vector index." }
            LocalVectorIndex.build(
                items = items,
                embedder = embedder,
                textSelector = textSelector,
                vectorSelector = vectorSelector,
            )
        }
    }

    fun resolvePath(path: String): Path {
        val candidate = Path.of(path)
        return if (candidate.isAbsolute) candidate else rootDir.resolve(candidate)
    }
}

private fun Map<String, Any?>.toStringValueMap(): Map<String, String> =
    entries.associate { (key, value) ->
        key to
            when (value) {
                is List<*> -> value.joinToString(", ") { item -> item?.toString().orEmpty() }
                null -> ""
                else -> value.toString()
            }
    }
