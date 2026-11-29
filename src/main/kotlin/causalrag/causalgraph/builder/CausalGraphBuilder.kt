package causalrag.causalgraph.builder

import causalrag.causalgraph.graph.DirectedGraph
import causalrag.generator.llm.LLMInterface
import causalrag.utils.EmbeddingModel
import causalrag.utils.EmbeddingModelFactory
import causalrag.utils.SimpleHashEmbedding
import causalrag.utils.cosineSimilarity
import io.github.oshai.kotlinlogging.KotlinLogging
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import kotlinx.serialization.json.putJsonArray
import lightrag.utils.writeStorageFileAtomically
import shared.chunking.DEFAULT_INGEST_CHUNK_OVERLAP_TOKEN_SIZE
import shared.chunking.DEFAULT_INGEST_CHUNK_TOKEN_SIZE
import shared.chunking.DEFAULT_TIKTOKEN_MODEL
import shared.chunking.chunkByTokenSizeWithOverlap
import shared.rag.IndexingFailure
import shared.rag.IndexingReport
import java.io.IOException
import java.nio.file.Files
import java.nio.file.Path
import java.security.MessageDigest
import java.util.HexFormat
import kotlin.coroutines.cancellation.CancellationException
import kotlin.math.max

private val logger = KotlinLogging.logger {}

/**
 * Normalized causal relationship extracted from text.
 *
 * @property cause Cause node text.
 * @property effect Effect node text.
 * @property confidence Optional confidence score in the extracted relation.
 * @property relation Directional predicate supplied by OpenIE, when available.
 */
data class CausalTriple(
    val cause: String,
    val effect: String,
    val confidence: Double?,
    val relation: String?,
) {
    constructor(cause: String, effect: String, confidence: Double? = null) : this(cause, effect, confidence, null)
}

/**
 * Extracts causal triples from free text using rule-based, LLM-based, or hybrid logic.
 *
 * @param method Extraction method: `"rule"`, `"llm"`, or `"hybrid"`.
 * @param llmInterface Optional LLM interface used by the `"llm"` and `"hybrid"` methods.
 */
@Suppress("TooGenericExceptionCaught")
class CausalTripleExtractor(
    private val method: String = "hybrid",
    private val llmInterface: LLMInterface? = null,
    private val ingestChunkTokenSize: Int = DEFAULT_INGEST_CHUNK_TOKEN_SIZE,
    private val ingestChunkOverlapTokenSize: Int = DEFAULT_INGEST_CHUNK_OVERLAP_TOKEN_SIZE,
) {
    internal var extractionTemperature = 0.1

    private val stopwords =
        setOf(
            "a",
            "an",
            "and",
            "are",
            "as",
            "at",
            "be",
            "because",
            "by",
            "can",
            "could",
            "for",
            "from",
            "has",
            "have",
            "if",
            "in",
            "into",
            "is",
            "it",
            "its",
            "leads",
            "of",
            "on",
            "or",
            "that",
            "the",
            "then",
            "this",
            "to",
            "was",
            "were",
            "which",
            "with",
        )

    private data class CausalPattern(
        val regex: Regex,
        val reversed: Boolean = false,
    )

    private val causalPatterns =
        listOf(
            CausalPattern(Regex("(?U)([\\w\\s]+?)\\s+causes\\s+([\\w\\s]+)", RegexOption.IGNORE_CASE)),
            CausalPattern(Regex("(?U)([\\w\\s]+?)\\s+results in\\s+([\\w\\s]+)", RegexOption.IGNORE_CASE)),
            CausalPattern(Regex("(?U)because of\\s+([\\w\\s]+?),\\s+([\\w\\s]+)", RegexOption.IGNORE_CASE)),
            CausalPattern(
                Regex("(?U)([\\w\\s]+?)\\s+is caused by\\s+([\\w\\s]+)", RegexOption.IGNORE_CASE),
                reversed = true,
            ),
            CausalPattern(Regex("(?U)if\\s+([\\w\\s]+?),\\s+then\\s+([\\w\\s]+)", RegexOption.IGNORE_CASE)),
            CausalPattern(Regex("(?U)([\\w\\s]+?)\\s+contributes to\\s+([\\w\\s]+)", RegexOption.IGNORE_CASE)),
            CausalPattern(Regex("(?U)([\\w\\s]+?)\\s+influences\\s+([\\w\\s]+)", RegexOption.IGNORE_CASE)),
            CausalPattern(Regex("(?U)([\\w\\s]+?)\\s+leads\\s+to\\s+([\\w\\s]+)", RegexOption.IGNORE_CASE)),
            CausalPattern(Regex("(?U)([\\w\\s]+?)\\s+triggers\\s+([\\w\\s]+)", RegexOption.IGNORE_CASE)),
            CausalPattern(Regex("(?U)([\\w\\s]+?)\\s+induces\\s+([\\w\\s]+)", RegexOption.IGNORE_CASE)),
            CausalPattern(Regex("(?U)([\\w\\s]+?)\\s+drives\\s+([\\w\\s]+)", RegexOption.IGNORE_CASE)),
        )

    /**
     * Extracts causal relationships from a text chunk.
     *
     * @param text Source text.
     * @return Deduplicated causal triples.
     */
    fun extract(text: String): List<CausalTriple> = extract(text) { _, _ -> }

    internal fun extract(
        text: String,
        onFailure: (Int, String) -> Unit,
    ): List<CausalTriple> =
        when (method) {
            "rule" -> {
                deduplicateTriples(ruleBasedExtraction(text))
            }

            "llm" -> {
                llmBasedExtraction(text, onFailure)
            }

            else -> {
                val ruleTriples = deduplicateTriples(ruleBasedExtraction(text))
                if (llmInterface != null) {
                    val llmTriples = llmBasedExtraction(text, onFailure)
                    val labeled =
                        llmTriples
                            .filter { !it.relation.isNullOrBlank() }
                            .map { it.cause.lowercase() to it.effect.lowercase() }
                            .toSet()
                    deduplicateTriples(ruleTriples.filterNot { (it.cause.lowercase() to it.effect.lowercase()) in labeled } + llmTriples)
                } else {
                    ruleTriples
                }
            }
        }

    private fun ruleBasedExtraction(text: String): List<CausalTriple> {
        val triples = mutableListOf<CausalTriple>()
        val cleanText = text.replace("\n", " ").trim()
        val sentences = cleanText.split(Regex("(?<!\\w\\.\\w.)(?<![A-Z][a-z]\\.)(?<=\\.|\\?|!)\\s"))
        for (sentence in sentences) {
            for (pattern in causalPatterns) {
                val matches = pattern.regex.findAll(sentence)
                for (match in matches) {
                    val groups = match.groupValues
                    if (groups.size >= 3) {
                        val cause =
                            if (pattern.reversed) {
                                normalizeCandidate(groups[2])
                            } else {
                                normalizeCandidate(groups[1])
                            }
                        val effect =
                            if (pattern.reversed) {
                                normalizeCandidate(groups[1])
                            } else {
                                normalizeCandidate(groups[2])
                            }
                        if (isValidNodeText(cause) && isValidNodeText(effect)) {
                            var conf = 0.8
                            if (cause.length < 5 || effect.length < 5) {
                                conf = 0.6
                            }
                            triples.add(CausalTriple(cause, effect, conf))
                        }
                    }
                }
            }
        }
        return triples
    }

    private fun llmBasedExtraction(
        text: String,
        onFailure: (Int, String) -> Unit,
    ): List<CausalTriple> {
        if (llmInterface == null) {
            logger.warn { "LLM interface not provided, cannot perform LLM-based extraction" }
            return emptyList()
        }
        val chunks =
            chunkByTokenSizeWithOverlap(
                content = text,
                chunkTokenSize = ingestChunkTokenSize,
                chunkOverlapTokenSize = ingestChunkOverlapTokenSize,
                model = DEFAULT_TIKTOKEN_MODEL,
            ).map { it.content }
        val allTriples = mutableListOf<CausalTriple>()
        for ((chunkIndex, chunk) in chunks.withIndex()) {
            val prompt = createCausalExtractionPrompt(chunk)
            try {
                val response =
                    llmInterface.generate(
                        prompt,
                        temperature = extractionTemperature,
                        jsonMode = true,
                        jsonArrayMode = true,
                    )
                allTriples.addAll(parseLlmResponse(response))
            } catch (ex: CancellationException) {
                throw ex
            } catch (ex: Exception) {
                logger.error(ex) { "Error during LLM extraction" }
                onFailure(chunkIndex, ex.message ?: ex.javaClass.simpleName)
            }
        }
        return deduplicateTriples(allTriples)
    }

    private fun createCausalExtractionPrompt(text: String): String =
        """Extract all causal relationships from the text below as a JSON list of objects.
Each object should have 'cause', 'relation' (the directional predicate, e.g. prevents), 'effect', and 'confidence' (0.0-1.0) fields.
Focus only on causal relationships, not merely correlations or temporal sequences.

TYPES OF CAUSAL RELATIONSHIPS TO IDENTIFY:
1. Direct causation: A directly causes B (e.g., "smoking causes lung cancer")
2. Mediated causation: A causes B through C (e.g., "smoking damages lung tissue, which leads to cancer")
3. Enabling causation: A creates conditions for B to occur (e.g., "drought creates conditions for wildfires")
4. Preventive causation: A prevents or reduces B (e.g., "vaccines prevent disease")
5. Contributory causation: A contributes to or increases risk of B (e.g., "pollution contributes to respiratory problems")

CONFIDENCE SCORING CRITERIA (0.0-1.0):
- 0.9-1.0: Explicit, unambiguous causal claim with strong causal language (causes, leads to, results in)
- 0.7-0.8: Clear causal relationship but with less explicit language (contributes to, influences)
- 0.5-0.6: Implied causation requiring some inference (associated with + mechanism described)
- 0.3-0.4: Suggested but uncertain causation (may cause, could lead to, is linked to)
- < 0.3: Primarily correlational or too uncertain to include

EXTRACTION GUIDELINES:
1. Focus on factual causal claims, not hypothetical or counterfactual statements
2. Extract the most specific cause and effect possible, avoiding overly general concepts
3. For complex causal chains (A→B→C→D), extract all individual links (A→B, B→C, C→D)
4. When multiple causes lead to the same effect, extract each relationship separately
5. Normalize forms but preserve key content (e.g., "global warming" vs "climate change")
6. Capture directional relationships correctly (what causes what)
7. When confidence is below 0.5, only include if the relationship is particularly significant

TEXT:
$text

OUTPUT FORMAT:
[
  {"cause": "climate change", "relation": "causes", "effect": "rising sea levels", "confidence": 0.95},
  {"cause": "rising sea levels", "relation": "causes", "effect": "coastal flooding", "confidence": 0.9},
  {"cause": "deforestation", "relation": "contributes to", "effect": "increased atmospheric CO2", "confidence": 0.85},
  {"cause": "regular exercise", "relation": "promotes", "effect": "reduced risk of heart disease", "confidence": 0.8}
]

Ensure your response contains ONLY the valid JSON array. Do not include any other explanation or text.
CAUSAL RELATIONSHIPS:"""

    private fun parseLlmResponse(response: String): List<CausalTriple> {
        val json = Json
        val text =
            response
                .trim()
                .removePrefix("```json")
                .removePrefix("```")
                .removeSuffix("```")
                .trim()
        val parsed = runCatching { json.parseToJsonElement(text) }.getOrNull()
        val rows =
            when (parsed) {
                is JsonArray -> {
                    parsed
                }

                is JsonObject -> {
                    listOf("triples", "data", "results").firstNotNullOfOrNull { parsed[it] as? JsonArray }
                        ?: if (safeExtractField(parsed, "cause").isNotBlank() && safeExtractField(parsed, "effect").isNotBlank()) {
                            JsonArray(listOf(parsed))
                        } else {
                            error("Missing causal extraction JSON relationships")
                        }
                }

                else -> {
                    val start = text.indexOf('[')
                    val end = text.lastIndexOf(']')
                    check(start >= 0 && end > start) { "Missing causal extraction JSON array" }
                    val candidate = text.substring(start, end + 1)
                    runCatching { json.parseToJsonElement(candidate) }.getOrElse {
                        Json { isLenient = true }.parseToJsonElement(fixJsonErrors(candidate))
                    } as JsonArray
                }
            }
        val triples = mutableListOf<CausalTriple>()
        for (element in rows) {
            if (element !is JsonObject) continue
            val cause = normalizeText(safeExtractField(element, "cause"))
            val effect = normalizeText(safeExtractField(element, "effect"))
            if (cause.isBlank() || effect.isBlank()) continue
            val confidence = safeExtractConfidence(element)
            val relation =
                (element["relation"] as? JsonPrimitive)
                    ?.takeIf { it.isString }
                    ?.content
                    ?.trim()
                    ?.takeIf { it.isNotEmpty() }
            triples.add(CausalTriple(cause, effect, confidence, relation))
        }
        return triples
    }

    private fun fixJsonErrors(jsonStr: String): String {
        var fixed = jsonStr
        // Convert single-quoted keys/values without touching apostrophes inside text.
        fixed =
            fixed
                .replace(Regex("'([^']*)'\\s*:"), "\"$1\":")
                .replace(Regex(":\\s*'([^']*)'(?=\\s*[},\\]])"), ": \"$1\"")
                .replace(Regex("\\[\\s*'([^']*)'(?=\\s*[,\\]])"), "[\"$1\"")
        fixed = fixed.replace(Regex(",\\s*]"), "]")
        fixed = fixed.replace(Regex("}\\s*\\{"), "},{")
        fixed = fixed.replace(Regex("([{,]\\s*)([a-zA-Z_][a-zA-Z0-9_]*)\\s*:"), "$1\"$2\":")
        return fixed
    }

    private fun safeExtractField(
        item: JsonObject,
        field: String,
    ): String {
        val alternatives =
            if (field == "cause") {
                listOf("source", "from", "antecedent", "reason", "origin")
            } else {
                listOf("target", "to", "consequent", "result", "destination", "outcome")
            }
        val keys = listOf(field) + alternatives + item.keys.filter { it.equals(field, ignoreCase = true) }
        for (key in keys) {
            val value = item[key] as? JsonPrimitive ?: continue
            if (value.isString && value.content.isNotBlank()) return value.content.trim()
        }
        return ""
    }

    private fun safeExtractConfidence(item: JsonObject): Double {
        val fields = listOf("confidence", "weight", "score", "probability", "certainty")
        for (field in fields) {
            val value = item[field]
            val number = (value as? JsonPrimitive)?.content?.toDoubleOrNull()
            if (number != null && number.isFinite()) return number.coerceIn(0.0, 1.0)
        }
        for ((key, value) in item) {
            if (key.equals("confidence", ignoreCase = true)) {
                val number = (value as? JsonPrimitive)?.content?.toDoubleOrNull()
                if (number != null && number.isFinite()) return number.coerceIn(0.0, 1.0)
            }
        }
        return 0.7
    }

    private fun normalizeText(text: String): String {
        var t = text.trim().trim('"', '\'')
        t = t.replace(Regex("\\s+"), " ")
        t = t.replace(Regex("[.,;:!?]$"), "")
        return t
    }

    private fun normalizeCandidate(text: String): String {
        var t = normalizeText(text)
        t = t.replace(Regex("^(which|that|this|these|those)\\s+", RegexOption.IGNORE_CASE), "")
        return t.trim()
    }

    private fun isValidNodeText(text: String): Boolean {
        if (text.length < 3) return false
        val tokens = text.lowercase().split(Regex("\\s+")).filter { it.isNotBlank() }
        if (tokens.isEmpty()) return false
        if (tokens.size == 1 && stopwords.contains(tokens[0])) return false
        if (tokens.all { stopwords.contains(it) }) return false
        return true
    }

    private fun deduplicateTriples(triples: List<CausalTriple>): List<CausalTriple> {
        val unique = mutableMapOf<Triple<String, String?, String>, CausalTriple>()
        for (triple in triples) {
            val key = Triple(triple.cause.lowercase(), triple.relation?.lowercase(), triple.effect.lowercase())
            val existing = unique[key]
            if (existing == null || (triple.confidence ?: 0.0) > (existing.confidence ?: 0.0)) {
                unique[key] = triple
            }
        }
        return unique.values.toList()
    }
}

/**
 * Builds and persists a causal graph from extracted causal triples.
 *
 * @param modelName Default embedding model name used when no embedding model is provided.
 * @param normalizeNodes Whether to merge similar node text into canonical graph nodes.
 * @param confidenceThreshold Minimum confidence required before an extracted triple is added.
 * @param nodeMergeSimilarityThreshold Similarity threshold used when deciding whether to merge nodes.
 * @param extractorMethod Triple extraction method passed to [CausalTripleExtractor].
 * @param llmInterface Optional LLM interface used for extraction and summarization.
 * @param graphPath Optional path to a previously saved graph to load during initialization.
 * @param embeddingModel Optional pre-configured embedding model to use instead of creating one.
 * @param embeddingApiKey Optional API key used when creating the default embedding model.
 * @param ingestChunkTokenSize Token size used when chunking documents for LLM extraction.
 * @param ingestChunkOverlapTokenSize Overlap size used when chunking documents for LLM extraction.
 */
@Suppress("TooGenericExceptionCaught")
class CausalGraphBuilder(
    modelName: String = "all-MiniLM-L6-v2",
    private val normalizeNodes: Boolean = true,
    private val confidenceThreshold: Double = 0.5,
    private val nodeMergeSimilarityThreshold: Double = 0.85,
    private val extractorMethod: String = "hybrid",
    llmInterface: LLMInterface? = null,
    graphPath: String? = null,
    embeddingModel: EmbeddingModel? = null,
    embeddingApiKey: String? = null,
    ingestChunkTokenSize: Int = DEFAULT_INGEST_CHUNK_TOKEN_SIZE,
    ingestChunkOverlapTokenSize: Int = DEFAULT_INGEST_CHUNK_OVERLAP_TOKEN_SIZE,
) {
    internal var extractionTemperature: Double
        get() = extractor.extractionTemperature
        set(value) {
            extractor.extractionTemperature = value
        }

    internal var embeddingSpace: String? = null

    private val relations = mutableMapOf<Pair<String, String>, MutableSet<String>>()

    internal fun edgeRelations(
        from: String,
        to: String,
    ): Set<String> = relations[from to to].orEmpty().toSet()

    private var graph = DirectedGraph()
    private val _nodeText: MutableMap<String, String> = mutableMapOf()

    /**
     * Canonical text labels for graph nodes keyed by node identifier.
     */
    val nodeText: Map<String, String> get() = _nodeText
    private val nodeVariants: MutableMap<String, MutableList<String>> = mutableMapOf()
    private val encoder: EmbeddingModel? =
        embeddingModel ?: EmbeddingModelFactory.createDefault(modelName, embeddingApiKey)
    private val _nodeEmbeddings: MutableMap<String, DoubleArray> = mutableMapOf()

    /**
     * Embeddings for graph nodes keyed by node identifier.
     */
    val nodeEmbeddings: Map<String, DoubleArray>
        get() = _nodeEmbeddings.mapValues { (_, embedding) -> embedding.copyOf() }
    private val extractor =
        CausalTripleExtractor(
            method = extractorMethod,
            llmInterface = llmInterface,
            ingestChunkTokenSize = ingestChunkTokenSize,
            ingestChunkOverlapTokenSize = ingestChunkOverlapTokenSize,
        )

    init {
        if (graphPath != null) {
            load(graphPath)
        }
    }

    /**
     * Adds extracted causal triples into the graph.
     *
     * @param triples Causal relationships to insert.
     */
    fun addTriples(triples: List<CausalTriple>) {
        for (triple in triples) {
            val confidence = triple.confidence ?: 1.0
            if (!confidence.isFinite() || confidence < confidenceThreshold) continue
            val causeId: String
            val effectId: String
            if (normalizeNodes) {
                causeId = getOrCreateNode(triple.cause)
                effectId = getOrCreateNode(triple.effect)
            } else {
                causeId = triple.cause
                effectId = triple.effect
                _nodeText[causeId] = triple.cause
                _nodeText[effectId] = triple.effect
            }
            triple.relation?.let { relations.getOrPut(causeId to effectId) { mutableSetOf() }.add(it) }
            val existingWeight = graph.edgeWeight(causeId, effectId)
            graph.addEdge(causeId, effectId, max(existingWeight ?: 0.0, confidence))
            if (encoder != null) {
                for (nodeId in listOf(causeId, effectId)) {
                    if (!_nodeEmbeddings.containsKey(nodeId)) {
                        val text = _nodeText[nodeId] ?: nodeId
                        _nodeEmbeddings[nodeId] = encoder.encode(text)
                    }
                }
            }
        }
    }

    private fun getOrCreateNode(text: String): String {
        if (encoder == null) return text
        val textEmb = encoder.encode(text)
        var bestMatch: String? = null
        var bestScore = 0.0
        // Linear scan over embeddings; acceptable for small graphs, can be optimized if needed.
        for ((nodeId, emb) in _nodeEmbeddings) {
            val score = cosineSimilarity(textEmb, emb)
            if (score > nodeMergeSimilarityThreshold && score > bestScore) {
                bestMatch = nodeId
                bestScore = score
            }
        }
        if (bestMatch != null) {
            nodeVariants.getOrPut(bestMatch) { mutableListOf() }.add(text)
            return bestMatch
        }
        _nodeText[text] = text
        _nodeEmbeddings[text] = textEmb
        return text
    }

    var lastIndexingReport: IndexingReport = IndexingReport()
        private set

    /**
     * Extracts triples from documents and adds them to the graph in batches.
     *
     * @param docs Documents to index.
     * @param batchSize Number of documents to process per batch.
     * @return Number of new edges added to the graph.
     */
    fun indexDocuments(
        docs: List<String>,
        batchSize: Int = 5,
    ): Int {
        val initialEdges = graph.numberOfEdges()
        lastIndexingReport = IndexingReport()
        val failures = mutableListOf<IndexingFailure>()
        val docBatches = docs.chunked(batchSize)
        var batchCount = 0
        for (batch in docBatches) {
            batchCount += 1
            val batchTriples = mutableListOf<CausalTriple>()
            val completed = mutableListOf<String>()
            for ((offset, doc) in batch.withIndex()) {
                if (doc.isBlank() || (extractorMethod != "llm" && doc.trim().length < 10)) {
                    completed += passageIdentity(doc)
                    continue
                }
                val failureCount = failures.size
                val documentIndex = (batchCount - 1) * batchSize + offset
                try {
                    batchTriples.addAll(
                        extractor.extract(doc) { chunkIndex, reason ->
                            failures.add(IndexingFailure("causal", "$documentIndex:$chunkIndex", reason))
                        },
                    )
                } catch (ex: CancellationException) {
                    throw ex
                } catch (ex: RuntimeException) {
                    logger.error(ex) { "Error extracting triples from document" }
                    failures.add(IndexingFailure("causal", "$documentIndex", ex.message ?: ex.javaClass.simpleName))
                }
                if (failures.size == failureCount) completed += passageIdentity(doc)
            }
            addTriples(batchTriples)
            completedPassages.addAll(completed)
            if (batchCount % 5 == 0 || batchCount == docBatches.size) {
                logger.info { "Processed batch $batchCount/${docBatches.size}: found ${batchTriples.size} causal relationships" }
            }
        }
        lastIndexingReport = IndexingReport(failures.toList())
        val newEdges = graph.numberOfEdges() - initialEdges
        logger.info { "Indexing complete: ${docs.size} documents processed" }
        logger.info { "Graph now has ${graph.numberOfNodes()} nodes and ${graph.numberOfEdges()} edges" }
        return newEdges
    }

    /**
     * Returns the underlying directed graph.
     *
     * @return Snapshot of the current graph state.
     */
    fun getGraph(): DirectedGraph = graph.copy()

    /** Read-only access for neighborhood traversal of the published index. */
    internal val retrievalGraph: DirectedGraph get() = graph

    internal val completedPassages = mutableSetOf<String>()

    internal fun hasCompletedPassage(text: String): Boolean = passageIdentity(text) in completedPassages

    private fun passageIdentity(text: String): String =
        HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(text.encodeToByteArray()))

    internal data class IndexState(
        val graph: DirectedGraph,
        val labels: Map<String, String>,
        val variants: Map<String, List<String>>,
        val embeddings: Map<String, DoubleArray>,
        val report: IndexingReport,
        val completedPassages: Set<String>,
        val relations: Map<Pair<String, String>, Set<String>> = emptyMap(),
    )

    internal fun snapshotState(): IndexState =
        IndexState(
            graph.copy(),
            _nodeText.toMap(),
            nodeVariants.mapValues { it.value.toList() },
            _nodeEmbeddings.toMap(),
            lastIndexingReport,
            completedPassages.toSet(),
            relations.mapValues { it.value.toSet() },
        )

    internal fun restoreState(state: IndexState) {
        relations.clear()
        state.relations.forEach { (edge, labels) -> relations[edge] = labels.toMutableSet() }
        graph = state.graph
        _nodeText.clear()
        _nodeText.putAll(state.labels)
        nodeVariants.clear()
        state.variants.forEach { (id, variants) -> nodeVariants[id] = variants.toMutableList() }
        _nodeEmbeddings.clear()
        _nodeEmbeddings.putAll(state.embeddings)
        lastIndexingReport = state.report
        completedPassages.clear()
        completedPassages.addAll(state.completedPassages)
    }

    /**
     * Clears all indexed graph state, node metadata, and cached embeddings.
     */
    fun clear() {
        completedPassages.clear()
        lastIndexingReport = IndexingReport()
        graph.clear()
        relations.clear()
        _nodeText.clear()
        nodeVariants.clear()
        _nodeEmbeddings.clear()
    }

    /**
     * Returns the canonical label and known variants for a node.
     *
     * @param nodeId Node identifier.
     * @return Canonical label followed by observed variants.
     */
    fun getNodeVariants(nodeId: String): List<String> {
        val variants = nodeVariants[nodeId] ?: emptyList()
        return listOfNotNull(_nodeText[nodeId]) + variants
    }

    /**
     * Returns the embedding for a node when available.
     *
     * @param nodeId Node identifier.
     * @return Embedding vector or `null`.
     */
    fun getEmbedding(nodeId: String): DoubleArray? = _nodeEmbeddings[nodeId]?.copyOf()

    /**
     * Returns the encoder used by the builder.
     *
     * @return Configured embedding model or `null`.
     */
    fun getEncoder(): EmbeddingModel? = encoder

    /**
     * Returns a line-oriented description of graph edges.
     *
     * @return Human-readable edge listing.
     */
    fun describeGraph(): String {
        if (graph.numberOfEdges() == 0) return "Empty causal graph (no causal relationships found)"
        return graph.edges().joinToString("\n") { edge ->
            val aText = _nodeText[edge.from] ?: edge.from
            val bText = _nodeText[edge.to] ?: edge.to
            "$aText -> $bText (confidence: ${"%.2f".format(edge.weight)})"
        }
    }

    /**
     * Saves the graph, node metadata, and embeddings to disk.
     *
     * @param filepath Output file path.
     * @return `true` when the graph is saved successfully.
     */
    fun save(filepath: String): Boolean =
        try {
            val json = Json { prettyPrint = true }
            val nodeJson =
                buildJsonObject {
                    for ((k, v) in _nodeText) {
                        put(k, v)
                    }
                }
            val variantsJson =
                buildJsonObject {
                    for ((k, v) in nodeVariants) {
                        putJsonArray(k) {
                            v.forEach { add(JsonPrimitive(it)) }
                        }
                    }
                }
            val edgesJsonArray =
                JsonArray(
                    graph.edges().map { edge ->
                        buildJsonObject {
                            put("from", edge.from)
                            put("to", edge.to)
                            put("weight", edge.weight)
                            relations[edge.from to edge.to]?.let { labels ->
                                putJsonArray("relations") { labels.forEach { add(JsonPrimitive(it)) } }
                            }
                        }
                    },
                )
            val root =
                buildJsonObject {
                    if (encoder is SimpleHashEmbedding) put("hashTokenizer", SimpleHashEmbedding.PROVIDER)
                    put("nodes", nodeJson)
                    embeddingSpace?.let { put("embeddingSpace", it) }
                    putJsonArray("completedPassages") { completedPassages.sorted().forEach { add(JsonPrimitive(it)) } }
                    put("variants", variantsJson)
                    put("edges", edgesJsonArray)
                    if (_nodeEmbeddings.isNotEmpty()) {
                        put(
                            "embeddings",
                            buildJsonObject {
                                for ((nodeId, emb) in _nodeEmbeddings) {
                                    putJsonArray(nodeId) {
                                        emb.forEach { add(JsonPrimitive(it)) }
                                    }
                                }
                            },
                        )
                    }
                }
            writeStorageFileAtomically(Path.of(filepath).toFile(), json.encodeToString(JsonElement.serializer(), root))
            true
        } catch (ex: IOException) {
            logger.error(ex) { "Error saving graph to $filepath" }
            false
        } catch (ex: RuntimeException) {
            logger.error(ex) { "Error saving graph to $filepath" }
            false
        }

    /**
     * Loads a serialized graph from disk.
     *
     * @param filepath Source file path.
     * @return `true` when the graph is loaded successfully.
     */
    fun load(filepath: String): Boolean {
        val path = Path.of(filepath)
        if (!Files.exists(path)) {
            logger.error { "Graph file not found: $filepath" }
            return false
        }
        val previous = snapshotState()
        return try {
            val json = Json { ignoreUnknownKeys = true }
            val root = json.parseToJsonElement(Files.readString(path)) as? JsonObject ?: return false
            require(
                root["nodes"] is JsonObject || root["vertices"] is JsonArray || root["edges"] is JsonArray ||
                    root["completedPassages"] is JsonArray,
            ) { "Missing graph data" }
            val nodesObj = root["nodes"] as? JsonObject ?: JsonObject(emptyMap())
            completedPassages.clear()
            (root["completedPassages"] as? JsonArray)?.forEach { (it as? JsonPrimitive)?.content?.let(completedPassages::add) }
            val verticesArray = root["vertices"] as? JsonArray ?: JsonArray(emptyList())
            val variantsObj = root["variants"] as? JsonObject ?: JsonObject(emptyMap())
            val edgesArray = root["edges"]?.let { it as JsonArray } ?: JsonArray(emptyList())
            val embeddingsObj = root["embeddings"] as? JsonObject

            graph.clear()
            relations.clear()
            _nodeText.clear()
            nodeVariants.clear()
            _nodeEmbeddings.clear()

            for ((k, v) in nodesObj) {
                _nodeText[k] = (v as? JsonPrimitive)?.content ?: k
            }
            val vertexIndexToNodeId = mutableMapOf<Int, String>()
            val shouldPopulateNodeTextFromVertices = _nodeText.isEmpty()
            if (verticesArray.isNotEmpty()) {
                for ((index, vertex) in verticesArray.withIndex()) {
                    if (vertex !is JsonObject) continue
                    val hashId = (vertex["hash_id"] as? JsonPrimitive)?.content
                    val name = (vertex["name"] as? JsonPrimitive)?.content
                    val content = (vertex["content"] as? JsonPrimitive)?.content
                    val nodeId =
                        when {
                            !hashId.isNullOrBlank() -> hashId
                            !name.isNullOrBlank() -> name
                            !content.isNullOrBlank() -> content
                            else -> index.toString()
                        }
                    vertexIndexToNodeId[index] = nodeId
                    if (shouldPopulateNodeTextFromVertices) {
                        val label =
                            when {
                                !content.isNullOrBlank() -> content
                                !name.isNullOrBlank() -> name
                                else -> nodeId
                            }
                        _nodeText[nodeId] = label
                    }
                }
            }
            for ((k, v) in variantsObj) {
                val list = mutableListOf<String>()
                if (v is JsonArray) {
                    for (item in v) {
                        list.add((item as? JsonPrimitive)?.content.orEmpty())
                    }
                }
                nodeVariants[k] = list
            }

            _nodeText.keys.forEach(graph::addNode)
            for (edge in edgesArray) {
                val (source, target, attributes) =
                    when (edge) {
                        is JsonObject -> {
                            Triple(edge["from"] ?: edge["source"], edge["to"] ?: edge["target"], edge)
                        }

                        is JsonArray -> {
                            require(edge.size == 3) { "Invalid Python graph edge" }
                            Triple(edge[0], edge[1], edge[2] as JsonObject)
                        }

                        else -> {
                            error("Invalid graph edge")
                        }
                    }
                val from = requireNotNull(resolveEdgeEndpoint(source, vertexIndexToNodeId))
                val to = requireNotNull(resolveEdgeEndpoint(target, vertexIndexToNodeId))
                val weight = attributes["weight"]?.let { (it as JsonPrimitive).content.toDouble() } ?: 1.0
                require(weight.isFinite()) { "Invalid weight for edge $from -> $to" }
                _nodeText.putIfAbsent(from, from)
                _nodeText.putIfAbsent(to, to)
                (attributes["relations"] as? JsonArray)?.let { labels ->
                    relations[from to to] = labels.mapNotNull { (it as? JsonPrimitive)?.content }.toMutableSet()
                }
                graph.addEdge(from, to, weight)
            }

            if (embeddingsObj != null &&
                (embeddingSpace == null || embeddingSpace == (root["embeddingSpace"] as? JsonPrimitive)?.content)
            ) {
                for ((nodeId, value) in embeddingsObj) {
                    val arr = value as? JsonArray ?: continue
                    val vector =
                        arr
                            .map { (it as JsonPrimitive).content.toDouble() }
                            .toDoubleArray()
                    require(vector.all(Double::isFinite)) { "Invalid embedding for node $nodeId" }
                    if (vector.isNotEmpty()) {
                        _nodeEmbeddings[nodeId] =
                            if (encoder is SimpleHashEmbedding && root["hashTokenizer"] == null) {
                                encoder.upgradeLegacyVector(_nodeText[nodeId] ?: nodeId, vector)
                            } else {
                                vector
                            }
                    }
                }
            }

            if (encoder != null) {
                for ((nodeId, text) in _nodeText) {
                    _nodeEmbeddings.getOrPut(nodeId) { encoder.encode(text) }
                }
            }
            true
        } catch (ex: IOException) {
            restoreState(previous)
            logger.error(ex) { "Error loading graph from $filepath" }
            false
        } catch (ex: RuntimeException) {
            restoreState(previous)
            logger.error(ex) { "Error loading graph from $filepath" }
            false
        }
    }

    private fun resolveEdgeEndpoint(
        endpoint: JsonElement?,
        vertexIndexToNodeId: Map<Int, String>,
    ): String? {
        val endpointPrimitive = endpoint as? JsonPrimitive ?: return null
        val rawValue = endpointPrimitive.content
        if (rawValue.isBlank()) {
            return null
        }
        val index = rawValue.toIntOrNull()
        return if (index != null && vertexIndexToNodeId.containsKey(index)) {
            vertexIndexToNodeId[index]
        } else {
            rawValue
        }
    }

    /**
     * Computes summary statistics for the current graph.
     *
     * @return Diagnostic statistics and top relationships.
     */
    fun getExtractionStatistics(): Map<String, Any> {
        if (graph.numberOfEdges() == 0) return mapOf("error" to "Graph is empty")
        val nodes = graph.numberOfNodes()
        val edges = graph.numberOfEdges()
        val inDegrees = graph.nodes().map { graph.inDegree(it) }
        val outDegrees = graph.nodes().map { graph.outDegree(it) }

        val edgeConfidences = graph.edges().sortedByDescending { it.weight }
        val topRelationships =
            edgeConfidences.take(10).map { edge ->
                mapOf(
                    "cause" to (_nodeText[edge.from] ?: edge.from),
                    "effect" to (_nodeText[edge.to] ?: edge.to),
                    "confidence" to edge.weight,
                )
            }

        val centralNodes =
            graph
                .nodes()
                .map { node ->
                    node to (graph.inDegree(node) + graph.outDegree(node))
                }.sortedByDescending { it.second }

        val centralConcepts =
            centralNodes.take(10).map { (node, degree) ->
                mapOf(
                    "concept" to (_nodeText[node] ?: node),
                    "connections" to degree,
                    "in_degree" to graph.inDegree(node),
                    "out_degree" to graph.outDegree(node),
                )
            }

        val density = if (nodes > 1) edges.toDouble() / (nodes.toLong() * (nodes - 1)) else 0.0

        val isDag = graph.isDag()
        val hasCycles = graph.hasCycle()
        val components = graph.weaklyConnectedComponents().size

        return mapOf(
            "graph_statistics" to
                mapOf(
                    "nodes" to nodes,
                    "edges" to edges,
                    "density" to density,
                    "is_dag" to isDag,
                    "has_cycles" to hasCycles,
                    "components" to components,
                ),
            "degree_statistics" to
                mapOf(
                    "max_in_degree" to (inDegrees.maxOrNull() ?: 0),
                    "avg_in_degree" to if (inDegrees.isNotEmpty()) inDegrees.average() else 0.0,
                    "max_out_degree" to (outDegrees.maxOrNull() ?: 0),
                    "avg_out_degree" to if (outDegrees.isNotEmpty()) outDegrees.average() else 0.0,
                ),
            "top_relationships" to topRelationships,
            "central_concepts" to centralConcepts,
        )
    }

    /**
     * Serializes the graph into a visualization payload.
     *
     * @param outputPath Optional output file path.
     * @param format Output format. Currently supports `json`.
     * @param maxNodes Maximum number of nodes to include.
     * @param minEdgeWeight Minimum edge weight threshold.
     * @param highlightNodes Optional nodes to flag as highlighted.
     * @param title Visualization title.
     * @return Serialized payload or output path, depending on [outputPath].
     */
    fun visualizeGraph(
        outputPath: String? = null,
        format: String = "json",
        maxNodes: Int = 100,
        minEdgeWeight: Double = 0.0,
        highlightNodes: List<String>? = null,
        title: String = "Causal Knowledge Graph",
    ): String? {
        if (graph.numberOfNodes() == 0) {
            logger.error { "Cannot visualize empty graph" }
            return null
        }

        var graphToViz: DirectedGraph = graph
        if (graph.numberOfNodes() > maxNodes) {
            val nodeImportance = mutableMapOf<String, Double>()
            for (edge in graph.edges()) {
                nodeImportance[edge.from] = (nodeImportance[edge.from] ?: 0.0) + edge.weight
                nodeImportance[edge.to] = (nodeImportance[edge.to] ?: 0.0) + edge.weight
            }
            val importantNodes =
                nodeImportance.entries
                    .sortedByDescending { it.value }
                    .take(maxNodes)
                    .map { it.key }
            graphToViz = graph.subgraph(importantNodes.toSet())
        }

        val filteredEdges = graphToViz.edges().filter { it.weight >= minEdgeWeight }
        val nodeSet = filteredEdges.flatMap { listOf(it.from, it.to) }.toSet()
        val filteredGraph = graphToViz.subgraph(nodeSet)

        return if (format.lowercase() == "json") {
            val json = Json { prettyPrint = true }
            val nodesJson =
                filteredGraph.nodes().map { node ->
                    buildJsonObject {
                        put("id", node)
                        put("label", _nodeText[node] ?: node)
                        put("in_degree", filteredGraph.inDegree(node))
                        put("out_degree", filteredGraph.outDegree(node))
                        put("highlighted", highlightNodes?.contains(node) ?: false)
                    }
                }
            val edgesJson =
                filteredEdges.map { edge ->
                    buildJsonObject {
                        put("source", edge.from)
                        put("target", edge.to)
                        put("weight", edge.weight)
                    }
                }
            val root =
                buildJsonObject {
                    putJsonArray("nodes") { nodesJson.forEach { add(it) } }
                    putJsonArray("edges") { edgesJson.forEach { add(it) } }
                    putJsonArray("metadata") {
                        add(buildJsonObject { put("title", title) })
                    }
                }
            val content = json.encodeToString(JsonElement.serializer(), root)
            if (outputPath != null) {
                Files.writeString(Path.of(outputPath), content)
                outputPath
            } else {
                content
            }
        } else {
            logger.warn { "Unsupported visualization format: $format" }
            null
        }
    }
}
