package causalrag.causalgraph.retriever

import causalrag.causalgraph.builder.CausalGraphBuilder
import causalrag.causalgraph.graph.DirectedGraph
import causalrag.utils.EmbeddingModel
import causalrag.utils.cosineSimilarity
import io.github.oshai.kotlinlogging.KotlinLogging

private val logger = KotlinLogging.logger {}

/** Inputs to query weighting, derived from one graph snapshot and one query embedding. */
data class CausalDiscovery(
    val nodeLabels: List<String>,
    val paths: List<List<String>>,
    val closestScores: List<Double>,
    val predicates: Map<Pair<String, String>, Set<String>> = emptyMap(),
)

/** Public-facing node labels and the directed edge predicates available for generation. */
internal data class CausalContextPath(
    val nodes: List<String>,
    val description: String? = null,
)

/**
 * Retrieves graph nodes and paths relevant to a natural-language query.
 *
 * @param builder Causal graph builder that provides graph structure, node text, and embeddings.
 * @param similarNodeThreshold Similarity threshold for adding semantically related nodes during path expansion.
 * @param restrictToExpandedSubgraph Use CausalHippo discovery with a seed endpoint inside the expanded neighborhood.
 */
@Suppress("TooGenericExceptionCaught")
class CausalPathRetriever(
    private val builder: CausalGraphBuilder,
    private val similarNodeThreshold: Double = 0.8,
    private val restrictToExpandedSubgraph: Boolean = false,
    private val discoveryHops: Int = 2,
) {
    private val graph: DirectedGraph
        get() = if (restrictToExpandedSubgraph) builder.retrievalGraph else builder.getGraph()
    private val nodeText = builder.nodeText
    private val encoder: EmbeddingModel? = builder.getEncoder()

    /**
     * Returns graph nodes that are semantically similar to the query.
     *
     * @param query User query.
     * @param topK Maximum number of nodes to return.
     * @param threshold Minimum similarity threshold.
     * @return Node identifiers paired with similarity scores.
     */
    fun retrieveNodes(
        query: String,
        topK: Int = 5,
        threshold: Double = 0.5,
    ): List<Pair<String, Double>> = retrieveNodes(query, topK, threshold, builder.nodeEmbeddings)

    internal fun retrieveNodes(
        query: String,
        topK: Int,
        threshold: Double,
        nodeEmbeddings: Map<String, DoubleArray>,
    ): List<Pair<String, Double>> {
        if (encoder == null || nodeEmbeddings.isEmpty()) {
            logger.warn { "Encoder or node embeddings not available" }
            return emptyList()
        }
        return try {
            val qEmb = encoder.encode(query)
            val scores = mutableMapOf<String, Double>()
            for ((nodeId, emb) in nodeEmbeddings) {
                if (emb.isEmpty() || emb.size != qEmb.size) continue
                val sim = cosineSimilarity(qEmb, emb)
                if (sim >= threshold) {
                    scores[nodeId] = sim
                }
            }
            scores.entries
                .sortedByDescending { it.value }
                .take(topK)
                .map { it.key to it.value }
        } catch (ex: java.util.concurrent.CancellationException) {
            throw ex
        } catch (ex: RuntimeException) {
            logger.error(ex) { "Error retrieving nodes" }
            emptyList()
        }
    }

    /**
     * Expands the query into a set of relevant causal nodes.
     *
     * @param query User query.
     * @param topK Maximum number of seed nodes to consider.
     * @param maxHops Number of ancestor or descendant hops to include.
     * @param includeSimilar Whether to include semantically similar nodes.
     * @return Relevant node identifiers.
     */
    fun retrievePathNodes(
        query: String,
        topK: Int = 5,
        maxHops: Int = discoveryHops,
        includeSimilar: Boolean = true,
    ): List<String> = neighborhood(query, topK, maxHops, includeSimilar).nodes

    private data class Neighborhood(
        val graph: DirectedGraph,
        val seeds: Set<String>,
        val nodes: List<String>,
    )

    private fun neighborhood(
        query: String,
        topK: Int,
        maxHops: Int,
        includeSimilar: Boolean,
    ): Neighborhood {
        val embeddings = builder.nodeEmbeddings
        val seeds = retrieveNodes(query, topK, 0.5, embeddings).map { it.first }
        return neighborhood(graph, seeds, maxHops, if (includeSimilar) embeddings else emptyMap())
    }

    private fun neighborhood(
        snapshot: DirectedGraph,
        seeds: List<String>,
        maxHops: Int,
        embeddings: Map<String, DoubleArray>,
    ): Neighborhood {
        if (seeds.isEmpty() || (restrictToExpandedSubgraph && maxHops == 0)) return Neighborhood(snapshot, emptySet(), emptyList())
        val nodes = expandPathNodes(snapshot, seeds, maxHops, embeddings, similarNodeThreshold)
        if (!restrictToExpandedSubgraph) return Neighborhood(snapshot, seeds.toSet(), nodes)
        val seedSet = seeds.toSet()
        val subgraph = snapshot.subgraph(nodes.toSet())
        val connected =
            subgraph
                .weaklyConnectedComponents()
                .filter { it.size > 1 && it.any(seedSet::contains) }
                .flatten()
                .toSet()
        return Neighborhood(subgraph, seedSet, nodes.filter(connected::contains))
    }

    internal fun retrievePathNodeLabels(query: String): List<String> = retrievePathNodes(query).map { nodeText[it] ?: it }

    /**
     * Finds causal paths between query-relevant nodes.
     *
     * @param query User query.
     * @param maxPaths Maximum number of paths to return.
     * @param minPathLength Minimum number of nodes in a returned path.
     * @param maxPathLength Maximum search depth.
     * @return Ordered node labels for each path.
     */
    fun retrievePaths(
        query: String,
        maxPaths: Int = 5,
        minPathLength: Int = 2,
        maxPathLength: Int = if (restrictToExpandedSubgraph) discoveryHops else 4,
    ): List<List<String>> = retrievePathIds(query, maxPaths, minPathLength, maxPathLength).map(::pathLabels)

    internal fun retrieveContextPaths(
        query: String,
        maxPaths: Int,
    ): List<CausalContextPath> =
        retrievePathIds(query, maxPaths, 2, discoveryHops).map { ids ->
            val nodes = pathLabels(ids)
            val relations = ids.zipWithNext(builder::edgeRelations)
            val description =
                if (relations.any { it.isNotEmpty() }) {
                    buildString {
                        append(nodes.first())
                        relations.forEachIndexed { index, predicates ->
                            if (predicates.isEmpty()) append(" → ") else append(predicates.sorted().joinToString(" / ", " —[", "]→ "))
                            append(nodes[index + 1])
                        }
                    }
                } else {
                    null
                }
            CausalContextPath(nodes, description)
        }

    private fun retrievePathIds(
        query: String,
        maxPaths: Int,
        minPathLength: Int,
        maxPathLength: Int,
    ): List<List<String>> {
        if (maxPaths <= 0) return emptyList()
        val region = neighborhood(query, topK = 5, maxHops = if (restrictToExpandedSubgraph) discoveryHops else 1, includeSimilar = true)
        return pathsIn(region, maxPaths, minPathLength, maxPathLength)
    }

    private fun pathLabels(ids: List<String>): List<String> = ids.map { nodeText[it] ?: it }

    internal fun discoverForWeighting(
        query: String,
        maxPaths: Int,
    ): CausalDiscovery {
        val embeddings = builder.nodeEmbeddings
        val ranked = retrieveNodes(query, 5, 0.0, embeddings)
        val seeds = ranked.filter { it.second >= 0.5 }.map { it.first }
        val region = neighborhood(graph, seeds, discoveryHops, embeddings)
        val paths = pathsIn(region, maxPaths, 2, discoveryHops)
        val predicates =
            paths.flatMap { it.zipWithNext() }.distinct().associate { (from, to) ->
                ((nodeText[from] ?: from).lowercase() to (nodeText[to] ?: to).lowercase()) to builder.edgeRelations(from, to)
            }
        return CausalDiscovery(
            region.nodes.map { nodeText[it] ?: it },
            paths.map(::pathLabels),
            ranked.take(2).map { it.second },
            predicates,
        )
    }

    private fun pathsIn(
        region: Neighborhood,
        maxPaths: Int,
        minPathLength: Int,
        maxPathLength: Int,
    ): List<List<String>> {
        val pathLimit = if (restrictToExpandedSubgraph) minOf(discoveryHops, maxPathLength) else maxPathLength
        return region.graph
            .shortestRelevantPaths(region.nodes, maxPaths, minPathLength, pathLimit, region.seeds.takeIf { restrictToExpandedSubgraph })
    }

    /**
     * Builds a short textual explanation of the causal paths relevant to a query.
     *
     * @param query User query.
     * @return Human-readable causal explanation.
     */
    fun getCausalExplanation(query: String): String {
        val paths = retrievePaths(query, maxPaths = 3)
        if (paths.isEmpty()) return "No relevant causal relationships found."
        val builder = StringBuilder()
        builder.append("Causal relationships relevant to '").append(query).append("':\n\n")
        for ((idx, path) in paths.withIndex()) {
            builder
                .append(idx + 1)
                .append(". ")
                .append(path.joinToString(" -> "))
                .append("\n")
        }
        return builder.toString()
    }

    /**
     * Extracts a subgraph containing query-relevant nodes.
     *
     * @param query User query.
     * @return Subgraph induced by the relevant nodes.
     */
    fun highlightSubgraph(query: String): DirectedGraph {
        val nodes = retrievePathNodes(query)
        return graph.subgraph(nodes.toSet())
    }
}

/** Expands causes and effects separately, then admits nodes similar to the mean seed embedding. */
internal fun expandPathNodes(
    graph: DirectedGraph,
    seeds: List<String>,
    maxHops: Int,
    embeddings: Map<String, DoubleArray>,
    similarThreshold: Double = 0.8,
): List<String> {
    val nodes = linkedSetOf<String>()
    for (seed in seeds) {
        nodes.add(seed)
        for (neighbors in listOf(graph::successors, graph::predecessors)) {
            var frontier = setOf(seed)
            val seen = mutableSetOf(seed)
            for (hop in 0 until maxHops) {
                frontier = frontier.flatMap(neighbors).filterTo(mutableSetOf()) { seen.add(it) }
                if (frontier.isEmpty()) break
                nodes.addAll(frontier)
            }
        }
    }
    val vectors = seeds.mapNotNull(embeddings::get)
    if (vectors.isNotEmpty()) {
        val mean = DoubleArray(vectors.first().size) { i -> vectors.sumOf { it[i] } / vectors.size }
        for ((node, vector) in embeddings) {
            if (node !in nodes && cosineSimilarity(mean, vector) > similarThreshold) nodes.add(node)
        }
    }
    return nodes.toList()
}
