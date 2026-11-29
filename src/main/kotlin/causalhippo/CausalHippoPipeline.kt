package causalhippo

import causalrag.CausalRagRunResult
import causalrag.causalgraph.builder.CausalGraphBuilder
import causalrag.causalgraph.retriever.CausalContextPath
import causalrag.causalgraph.retriever.CausalPathRetriever
import causalrag.generator.llm.LLMInterface
import causalrag.generator.promptbuilder.PromptBuilder
import causalrag.retriever.Bm25Retriever
import causalrag.retriever.HippoRagSemanticMode
import causalrag.retriever.HippoRagSemanticRetrieverAdapter
import causalrag.retriever.HybridRetriever
import causalrag.utils.EmbeddingModel
import hipporag.HippoRagEngine
import hipporag.config.BaseConfig
import hipporag.embeddingmodel.getEmbeddingModel
import kotlinx.serialization.json.Json
import shared.chunking.DEFAULT_INGEST_CHUNK_OVERLAP_TOKEN_SIZE
import shared.chunking.DEFAULT_INGEST_CHUNK_TOKEN_SIZE
import shared.chunking.DEFAULT_PROMPT_CONTEXT_TOKEN_BUDGET
import shared.chunking.DEFAULT_TIKTOKEN_MODEL
import shared.chunking.chunkByTokenSizeWithOverlap
import shared.config.CausalRagConfig
import shared.config.CommonRagConfigLoader
import shared.rag.IndexingReport
import java.nio.file.Files
import java.nio.file.Path

private const val ANSWER_TEMPERATURE = 0.0
private const val ANSWER_INSTRUCTIONS =
    "Ground the answer in the retrieved passages and directed relationships. Preserve the direction and meaning of each predicate. " +
        "For causal questions, correlation alone is insufficient. For factual questions, a passage can support the answer on its own. " +
        "If the evidence is insufficient, give unknown as the answer in the requested format."

private val hippoCausalRagConfigJson = Json { ignoreUnknownKeys = true }

internal fun PromptBuilder.buildCausalHippoPrompt(
    query: String,
    passages: List<String>,
    paths: List<CausalContextPath>,
    budget: Int,
    summarize: Boolean,
): PromptBuilder.BudgetedPrompt =
    buildBudgetedContext(
        query,
        passages,
        paths,
        budget,
        summarize,
        answerInstructions = ANSWER_INSTRUCTIONS,
        summaryTemperature = ANSWER_TEMPERATURE,
    )

internal fun LLMInterface.generateCausalHippoAnswer(
    prompt: String,
    templateStyle: String,
): String = generate(prompt, temperature = ANSWER_TEMPERATURE, jsonMode = templateStyle.equals("experiments", ignoreCase = true))

/**
 * Two-stage QA pipeline that uses HippoRAG for broad candidate recall and CausalRAG for causal validation.
 *
 * The design keeps HippoRAG's graph-assisted semantic recall while relying on the causal graph to rerank
 * and explain answers for causality-sensitive questions.
 */
@Suppress("TooGenericExceptionCaught")
class CausalHippoPipeline(
    modelName: String = "gpt-4o-mini",
    embeddingModel: String = "text-embedding-3-small",
    configPath: String? = null,
    templateStyle: String? = null,
    hippoConfig: BaseConfig? = null,
    hippoSemanticMode: HippoRagSemanticMode = HippoRagSemanticMode.GRAPH,
    private val semanticWeight: Double = 0.4,
    private val causalWeight: Double = 0.5,
    private val bm25Weight: Double = 0.1,
    minCausalMatches: Int = 0,
    private val dynamicWeightingEnabled: Boolean = true,
    private val twoPassAdaptiveEnabled: Boolean = true,
    private val confidenceBasedSwitchEnabled: Boolean = true,
) {
    private val config: CausalRagConfig? = configPath?.let { loadConfig(it) }
    private val effectiveModelName = config?.modelName ?: modelName
    private val effectiveEmbeddingModel = config?.embeddingModel ?: embeddingModel
    private val effectiveGraphPath = config?.graphPath
    private val effectiveLlmProvider = config?.llmProvider ?: "openai"
    private val effectiveLlmApiKey = config?.llmApiKey ?: System.getenv("OPENAI_API_KEY")
    private val effectiveLlmBaseUrl = config?.llmBaseUrl
    private val effectiveEmbeddingApiKey = config?.embeddingApiKey ?: System.getenv("OPENAI_API_KEY")
    private val effectiveTemplateStyle = templateStyle ?: config?.templateStyle ?: "detailed"
    private val effectiveHippoSemanticMode = config?.semanticMode?.let { parseSemanticMode(it) } ?: hippoSemanticMode
    private val effectiveMinCausalMatches = config?.minCausalMatches ?: minCausalMatches
    private val effectiveIngestChunkTokenSize = config?.ingestChunkTokenSize ?: DEFAULT_INGEST_CHUNK_TOKEN_SIZE
    private val effectiveIngestChunkOverlapTokenSize =
        config?.ingestChunkOverlapTokenSize ?: DEFAULT_INGEST_CHUNK_OVERLAP_TOKEN_SIZE
    private val effectivePromptContextTokenBudget =
        config?.promptContextTokenBudget ?: DEFAULT_PROMPT_CONTEXT_TOKEN_BUDGET
    private val liveFiles = HybridIndexFiles(resolveHippoConfig(hippoConfig))
    private val promptBuilder by lazy { PromptBuilder(templateStyle = effectiveTemplateStyle, llmInterface = llm) }

    internal val llm: LLMInterface =
        LLMInterface(
            modelName = effectiveModelName,
            provider = effectiveLlmProvider,
            apiKey = effectiveLlmApiKey,
            baseUrl = effectiveLlmBaseUrl,
        )

    private data class Index(
        val hippo: HippoRagEngine,
        val graph: CausalGraphBuilder,
        val bm25: Bm25Retriever,
        val paths: CausalPathRetriever,
        val hybrid: HybridRetriever,
    )

    private val causalEncoder by lazy {
        val config = liveFiles.config.forEmbedding()
        val model = getEmbeddingModel().create(config, config.embeddingModelName)
        object : EmbeddingModel {
            override fun encode(text: String): DoubleArray = model.batchEncode(listOf(text), norm = true).single()
        }
    }

    private fun createGraph(): CausalGraphBuilder =
        CausalGraphBuilder(
            modelName = effectiveEmbeddingModel,
            embeddingModel = causalEncoder,
            extractorMethod = "llm",
            llmInterface = llm,
            ingestChunkTokenSize = effectiveIngestChunkTokenSize,
            ingestChunkOverlapTokenSize = effectiveIngestChunkOverlapTokenSize,
        ).apply {
            extractionTemperature = 0.0
            embeddingSpace = liveFiles.embeddingSpace
        }

    private fun readGraph(path: Path?): CausalGraphBuilder =
        createGraph().also { builder ->
            if (path != null) check(builder.load(path.toString())) { "Could not load causal graph from '$path'" }
        }

    private fun createIndex(
        hippo: HippoRagEngine,
        graph: CausalGraphBuilder,
    ): Index {
        val bm25 = Bm25Retriever()
        val passages = hippo.indexedPassages()
        if (passages.isNotEmpty()) bm25.indexDocuments(passages)
        val hops = config?.causalDiscoveryHops ?: 2
        val threshold = config?.causalSimilarityThreshold ?: 0.8
        require(hops >= 0) { "causalDiscoveryHops must be nonnegative" }
        require(threshold in -1.0..1.0) { "causalSimilarityThreshold must be a cosine similarity in [-1, 1]" }
        val paths = CausalPathRetriever(graph, similarNodeThreshold = threshold, restrictToExpandedSubgraph = true, discoveryHops = hops)
        val hybrid =
            HybridRetriever(
                semanticRetriever = HippoRagSemanticRetrieverAdapter(hippo, mode = effectiveHippoSemanticMode),
                graphRetriever = paths,
                semanticWeight = semanticWeight,
                causalWeight = causalWeight,
                bm25Weight = bm25Weight,
                minCausalMatches = effectiveMinCausalMatches,
                bm25Retriever = bm25,
                dynamicWeightingEnabled = dynamicWeightingEnabled,
                twoPassAdaptiveEnabled = twoPassAdaptiveEnabled,
                confidenceBasedSwitchEnabled = confidenceBasedSwitchEnabled,
                predicateEvidenceMatcher = ::supportsDirectedRelation,
                nodeMentionPattern = ::nodeMentionPattern,
                causalDiscovery = paths::discoverForWeighting,
            )
        return Index(hippo, graph, bm25, paths, hybrid)
    }

    private var current =
        createIndex(
            HippoRagEngine(liveFiles.config),
            readGraph(liveFiles.causalGraph.takeIf(Files::isRegularFile) ?: effectiveGraphPath?.let(Path::of)),
        )

    internal val hippoRag get() = current.hippo
    internal val graphBuilder get() = current.graph
    internal val graphRetriever get() = current.paths
    internal val bm25Retriever get() = current.bm25
    internal val hybridRetriever get() = current.hybrid

    var lastIndexingReport: IndexingReport = IndexingReport()
        private set

    /** Adds chunks to a staged copy of the current corpus. */
    @Synchronized
    fun index(documents: List<String>) {
        val prepared = chunkDocumentsForIngest(documents).distinct()
        if (prepared.isNotEmpty()) updateIndex(prepared, replace = false)
    }

    /** Replaces the complete corpus after all three retrieval indexes can be built. */
    @Synchronized
    fun reindex(documents: List<String>) {
        updateIndex(chunkDocumentsForIngest(documents).distinct(), replace = true)
    }

    private fun updateIndex(
        prepared: List<String>,
        replace: Boolean,
    ) {
        liveFiles.withStaging { staged ->
            if (!replace) liveFiles.copyTo(staged)
            val stagedHippo = HippoRagEngine(staged.config)
            if (!replace) stagedHippo.copyUnsavedOpenieFrom(current.hippo)
            val oldPassages = stagedHippo.indexedPassages().toSet()
            val graph =
                when {
                    replace -> createGraph()
                    Files.isRegularFile(staged.causalGraph) -> readGraph(staged.causalGraph)
                    else -> createGraph().also { it.restoreState(current.graph.snapshotState()) }
                }
            stagedHippo.indexPreparedChunks(prepared)
            staged.syncRestoredOpenie(stagedHippo)
            val allPassages = stagedHippo.indexedPassages()
            check(allPassages.toSet() == oldPassages + prepared) { "HippoRAG did not index the complete corpus" }
            val causalInputs = allPassages.filterNot(graph::hasCompletedPassage)
            graph.indexDocuments(causalInputs)
            check(graph.save(staged.causalGraph.toString())) { "Could not stage causal graph" }
            val report = IndexingReport(graph.lastIndexingReport.failures + stagedHippo.lastIndexingReport.failures)
            publish(staged, graph, stagedHippo)
            lastIndexingReport = report
        }
    }

    private fun publish(
        staged: HybridIndexFiles,
        graph: CausalGraphBuilder,
        stagedHippo: HippoRagEngine? = null,
    ) {
        liveFiles.install(staged) {
            val hippo = HippoRagEngine(liveFiles.config.copy(forceIndexFromScratch = false))
            if (stagedHippo != null) hippo.copyUnsavedOpenieFrom(stagedHippo)
            current = createIndex(hippo, graph)
        }
    }

    @Synchronized
    internal fun saveSnapshot(target: Path) {
        liveFiles.saveSnapshot(target, graphBuilder, current.hippo)
    }

    @Synchronized
    internal fun loadSnapshot(source: Path) {
        liveFiles.withStaging { staged ->
            liveFiles.readSnapshot(source, staged, current.hippo)
            val graph = readGraph(staged.causalGraph)
            publish(staged, graph)
            lastIndexingReport = IndexingReport()
        }
    }

    @Synchronized
    fun retrieveContext(
        query: String,
        topK: Int = 5,
    ): List<String> = preparePrompt(query, topK, maxPaths = 3, summarize = false).passages

    @Synchronized
    fun retrieveCausalPaths(
        query: String,
        maxPaths: Int = 3,
    ): List<List<String>> = if (query.isBlank()) emptyList() else current.paths.retrievePaths(query, maxPaths = maxPaths.coerceAtLeast(0))

    @Synchronized
    internal fun preparePrompt(
        query: String,
        topK: Int,
        maxPaths: Int,
        summarize: Boolean,
        rerank: Boolean = true,
    ): PromptBuilder.BudgetedPrompt {
        if (query.isBlank()) return PromptBuilder.BudgetedPrompt("", emptyList(), emptyList())
        return promptBuilder.buildCausalHippoPrompt(
            query,
            if (rerank) {
                current.hybrid.retrieve(query, topK = topK.coerceAtLeast(1))
            } else {
                HippoRagSemanticRetrieverAdapter(
                    current.hippo,
                    effectiveHippoSemanticMode,
                ).searchWithScores(query, topK.coerceAtLeast(1)).map { it.first }
            },
            current.paths.retrieveContextPaths(query, maxPaths),
            effectivePromptContextTokenBudget,
            summarize,
        )
    }

    @Synchronized
    fun runWithContext(
        query: String,
        topK: Int = 5,
        maxPaths: Int = 3,
        rerank: Boolean = true,
    ): CausalRagRunResult {
        val evidence = preparePrompt(query, topK, maxPaths, summarize = true, rerank = rerank)
        val answer = if (evidence.text.isEmpty()) "" else llm.generateCausalHippoAnswer(evidence.text, effectiveTemplateStyle)
        return CausalRagRunResult(answer, evidence.passages, evidence.paths)
    }

    fun run(
        query: String,
        topK: Int = 5,
    ): String = runWithContext(query, topK).answer

    private fun loadConfig(configPath: String): CausalRagConfig {
        val path = Path.of(configPath)
        require(Files.exists(path)) { "Config file not found: $configPath" }
        val content = Files.readString(path)
        return CommonRagConfigLoader.parseOrNull(content)?.toCausalRagConfig()
            ?: hippoCausalRagConfigJson.decodeFromString(CausalRagConfig.serializer(), content)
    }

    private fun resolveHippoConfig(initial: BaseConfig?): BaseConfig =
        (initial ?: BaseConfig()).copy().apply {
            llmName = effectiveModelName
            embeddingModelName = effectiveEmbeddingModel
            llmProvider = normalizeHippoProvider(llmProvider, effectiveLlmProvider)
            embeddingProvider = normalizeHippoProvider(embeddingProvider, effectiveLlmProvider)
            embeddingApiKey = config?.embeddingApiKey?.takeIf { it.isNotBlank() } ?: embeddingApiKey
            if (openAiApiKey.isNullOrBlank()) {
                openAiApiKey = effectiveLlmApiKey ?: effectiveEmbeddingApiKey
            }
            if (llmBaseUrl == null) {
                llmBaseUrl = effectiveLlmBaseUrl
            }
            if (embeddingBaseUrl == null) {
                embeddingBaseUrl = effectiveLlmBaseUrl
            }
            if (saveDir == BaseConfig().saveDir) {
                saveDir = "outputs/hippo-causal"
            }
        }

    private fun normalizeHippoProvider(
        current: String?,
        fallback: String,
    ): String =
        current?.lowercase()
            ?: when (fallback.lowercase()) {
                "openai", "ollama", "gemini" -> fallback.lowercase()
                else -> "openai"
            }

    private fun parseSemanticMode(raw: String): HippoRagSemanticMode =
        when (raw.lowercase()) {
            "graph" -> HippoRagSemanticMode.GRAPH
            "dpr" -> HippoRagSemanticMode.DPR
            else -> throw IllegalArgumentException("Invalid semanticMode '$raw'. Expected 'graph' or 'dpr'.")
        }

    private fun chunkDocumentsForIngest(documents: List<String>): List<String> =
        documents
            .asSequence()
            .filter { it.isNotBlank() }
            .flatMap { doc ->
                chunkByTokenSizeWithOverlap(
                    content = doc,
                    chunkTokenSize = effectiveIngestChunkTokenSize,
                    chunkOverlapTokenSize = effectiveIngestChunkOverlapTokenSize,
                    model = DEFAULT_TIKTOKEN_MODEL,
                ).asSequence()
            }.map { it.content }
            .filter { it.isNotBlank() }
            .toList()
}

@Deprecated(
    message = "Use CausalHippoPipeline",
    replaceWith = ReplaceWith("CausalHippoPipeline"),
)
typealias HippoCausalRAGPipeline = CausalHippoPipeline
