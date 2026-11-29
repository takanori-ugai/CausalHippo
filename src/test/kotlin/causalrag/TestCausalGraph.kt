package causalrag

import causalrag.causalgraph.builder.CausalGraphBuilder
import causalrag.causalgraph.builder.CausalTriple
import causalrag.causalgraph.graph.DirectedGraph
import causalrag.causalgraph.retriever.CausalPathRetriever
import causalrag.utils.EmbeddingModel
import io.mockk.every
import io.mockk.mockk
import java.nio.file.Files
import java.nio.file.Path
import java.util.concurrent.CancellationException
import kotlin.test.AfterTest
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNotNull
import kotlin.test.assertSame
import kotlin.test.assertTrue

/**
 * Tests causal graph construction, persistence, and path retrieval.
 */
class TestCausalGraph {
    private lateinit var builder: CausalGraphBuilder
    private lateinit var retriever: CausalPathRetriever
    private lateinit var tempFile: Path

    private val testDocuments =
        listOf(
            "Climate change causes rising sea levels.",
            "Rising sea levels leads to coastal flooding.",
            "Coastal flooding causes population displacement.",
        )

    /**
     * Initializes a small graph and retriever for each test.
     */
    @BeforeTest
    fun setUp() {
        builder = CausalGraphBuilder(extractorMethod = "rule")
        builder.indexDocuments(testDocuments)
        retriever = CausalPathRetriever(builder)
        tempFile = Files.createTempFile("causalrag-graph", ".json")
    }

    /**
     * Cleans up temporary files created during testing.
     */
    @AfterTest
    fun tearDown() {
        Files.deleteIfExists(tempFile)
    }

    @Test
    fun invalidSnapshotsLeaveThePreviouslyIndexedGraphQueryable() {
        val previous = builder.getGraph().edges()
        val paths = retriever.retrievePaths("climate change")
        assertTrue(previous.isNotEmpty())
        for (invalid in listOf(
            """{}""",
            """{"edges":[false]}""",
            """{"edges":[{"from":"rain"}]}""",
            """{"edges":[{"to":"flood"}]}""",
            """{"edges":[["rain","flood",{"weight":"NaN"}]]}""",
            """{"nodes":{"rain":"rain"},"embeddings":{"rain":["Infinity"]}}""",
        )) {
            Files.writeString(tempFile, invalid)
            assertTrue(!builder.load(tempFile.toString()), invalid)
            assertEquals(previous, builder.getGraph().edges())
            assertEquals(paths, retriever.retrievePaths("climate change"))
        }
        assertTrue(!builder.load(tempFile.parent.toString()))
        assertEquals(previous, builder.getGraph().edges())
    }

    /**
     * Verifies that causal edges are extracted into the graph.
     */
    @Test
    fun testGraphConstruction() {
        val graph = builder.getGraph()
        assertTrue(graph.numberOfNodes() > 0)
        assertTrue(graph.numberOfEdges() > 0)

        assertTrue(hasRelation("climate change", "rising sea levels"))
        assertTrue(hasRelation("rising sea levels", "coastal flooding"))
        assertTrue(hasRelation("coastal flooding", "population displacement"))
    }

    /**
     * Verifies that graphs can be saved and loaded without losing structure.
     */
    @Test
    fun testSaveLoadGraph() {
        builder.save(tempFile.toString())
        assertTrue(Files.exists(tempFile))

        val newBuilder = CausalGraphBuilder(extractorMethod = "rule")
        val loaded = newBuilder.load(tempFile.toString())
        assertTrue(loaded)

        val original = builder.getGraph()
        val reloaded = newBuilder.getGraph()
        assertTrue(reloaded.numberOfNodes() > 0)
        assertTrue(reloaded.numberOfEdges() > 0)
        assertTrue(hasRelation("climate change", "rising sea levels", newBuilder))
        assertEquals(original.numberOfNodes(), reloaded.numberOfNodes(), "Node count mismatch after reload")
        assertEquals(original.numberOfEdges(), reloaded.numberOfEdges(), "Edge count mismatch after reload")
    }

    @Test
    fun blankPassagesAreMarkedCompleteWithoutChangingTheGraph() {
        val nodeCount = builder.getGraph().numberOfNodes()
        val edgeCount = builder.getGraph().numberOfEdges()
        builder.indexDocuments(listOf("   "))
        assertTrue(builder.hasCompletedPassage("   "))
        assertEquals(nodeCount, builder.getGraph().numberOfNodes())
        assertEquals(edgeCount, builder.getGraph().numberOfEdges())
    }

    @Test
    fun snapshotKeepsValidCompletedPassagesAlongsideUnknownEntries() {
        Files.writeString(tempFile, """{"completedPassages":["example",{},[]]}""")
        assertTrue(builder.load(tempFile.toString()))
        assertEquals(setOf("example"), builder.completedPassages)
    }

    /**
     * Verifies that loader accepts legacy `vertices` + index-based edge schema.
     */
    @Test
    fun testLoadLegacyVerticesSchema() {
        val legacyJson =
            """
            {
              "vertices": [
                { "hash_id": "entity-a", "content": "climate change" },
                { "hash_id": "entity-b", "content": "sea level rise" }
              ],
              "edges": [
                { "source": 0, "target": 1, "weight": 0.75 }
              ]
            }
            """.trimIndent()
        Files.writeString(tempFile, legacyJson)

        val newBuilder = CausalGraphBuilder(extractorMethod = "rule")
        val loaded = newBuilder.load(tempFile.toString())

        assertTrue(loaded)
        assertEquals(2, newBuilder.getGraph().numberOfNodes())
        assertEquals(1, newBuilder.getGraph().numberOfEdges())
        assertTrue(hasRelation("climate change", "sea level rise", newBuilder))
        val restored = CausalPathRetriever(newBuilder)
        val reranker = causalrag.reranker.CausalPathReranker(restored, pathMatchWeight = 0.0)
        val ranked = reranker.rerank("climate change", listOf("entity-a", "climate change"))
        assertEquals("climate change" to 1.0, ranked.first())
    }

    /**
     * Verifies that the retriever can recover causal paths from the graph.
     */
    @Test
    fun testCausalPathRetrieval() {
        val paths = retriever.retrievePaths("What are the effects of climate change?", maxPaths = 3)
        assertTrue(paths.isNotEmpty())
        val hasClimatePath =
            paths.any { path ->
                path.isNotEmpty() && path.first().lowercase().contains("climate change")
            }
        assertTrue(hasClimatePath, "Should find paths starting with climate change")
    }

    @Test
    fun pythonSnapshotRestoresWeightedDirectedEdgesVariantsAndIsolatedNodes() {
        Files.writeString(
            tempFile,
            """{"nodes":{"1":"rain","2":"flood","3":"heat"},"variants":{"1":["rainfall"]},"edges":[["1","2",{"weight":0.75}]]}""",
        )
        val graph = CausalGraphBuilder(extractorMethod = "rule", embeddingApiKey = "")
        assertTrue(graph.load(tempFile.toString()))
        assertEquals(setOf("1", "2", "3"), graph.getGraph().nodes())
        assertEquals(
            0.75,
            graph
                .getGraph()
                .edges()
                .single()
                .weight,
        )
        assertEquals(setOf("2"), graph.getGraph().successors("1"))
        assertEquals(listOf("rain", "rainfall"), graph.getNodeVariants("1"))
        Files.writeString(tempFile, """{"nodes":{},"edges":[["broken"]]}""")
        assertTrue(!graph.load(tempFile.toString()))
        assertEquals(setOf("2"), graph.getGraph().successors("1"))
    }

    @Test
    fun shortestPathsAreSelectedAcrossAllRelevantPairs() {
        val graph = DirectedGraph()
        for (via in listOf("one", "two", "three")) {
            graph.addEdge("a", via, 1.0)
            graph.addEdge(via, "b", 1.0)
        }
        graph.addEdge("c", "a", 1.0)
        graph.addEdge("b", "a", 1.0)
        val endpoints = listOf("a", "b", "c")
        assertEquals(listOf(listOf("b", "a")), graph.shortestRelevantPaths(endpoints, maxPaths = 1))
        assertEquals(
            listOf(listOf("a", "one", "b"), listOf("a", "two", "b")),
            graph.shortestRelevantPaths(endpoints, maxPaths = 2, minNodes = 3, maxHops = 2),
        )
        assertTrue(graph.shortestRelevantPaths(endpoints, maxPaths = 0).isEmpty())
    }

    /**
     * Verifies that relevant nodes are returned for a query.
     */
    @Test
    fun testQueryRelevance() {
        val nodes =
            retriever.retrieveNodes(
                "How does climate change affect coastal infrastructure?",
                topK = 10,
                threshold = 0.0,
            )
        assertTrue(nodes.isNotEmpty())
        val labels = nodes.map { (nodeId, _) -> builder.nodeText[nodeId] ?: nodeId }
        val required = listOf("climate change", "coastal flooding")
        for (term in required) {
            assertTrue(labels.any { it.lowercase().contains(term) }, "Should find $term in relevant nodes")
        }
    }

    /**
     * Verifies that induced subgraphs retain selected isolated nodes.
     */
    @Test
    fun testSubgraphPreservesIsolatedNodes() {
        val graph = DirectedGraph()
        graph.addEdge("a", "b", 1.0)
        graph.addEdge("b", "c", 1.0)
        graph.addEdge("isolated", "isolated-target", 1.0)

        val subgraph = graph.subgraph(setOf("a", "b", "isolated-target"))

        assertEquals(setOf("a", "b", "isolated-target"), subgraph.nodes())
        assertEquals(1, subgraph.numberOfEdges())
        assertTrue(subgraph.edgeWeight("a", "b") != null)
        assertEquals(0, subgraph.inDegree("isolated-target"))
        assertEquals(0, subgraph.outDegree("isolated-target"))
    }

    /**
     * Verifies that node embedding accessors return defensive copies.
     */
    @Test
    fun testEmbeddingAccessorsDoNotExposeMutableState() {
        val anyNodeId = builder.nodeEmbeddings.keys.first()

        val fromGetter = assertNotNull(builder.getEmbedding(anyNodeId))
        val getterOriginal = fromGetter.copyOf()
        fromGetter[0] += 123.0
        assertTrue(builder.getEmbedding(anyNodeId)!!.contentEquals(getterOriginal))

        val fromMap = assertNotNull(builder.nodeEmbeddings[anyNodeId])
        val mapOriginal = fromMap.copyOf()
        fromMap[0] -= 456.0
        assertTrue(builder.nodeEmbeddings[anyNodeId]!!.contentEquals(mapOriginal))
    }

    /**
     * Verifies that repeated triples preserve the highest observed confidence.
     */
    @Test
    fun testDuplicateTriplesKeepHighestConfidence() {
        val localBuilder = CausalGraphBuilder(normalizeNodes = false, extractorMethod = "rule")
        localBuilder.addTriples(
            listOf(
                CausalTriple("rain", "flooding", 0.9),
                CausalTriple("rain", "flooding", 0.6),
            ),
        )

        val weight = localBuilder.getGraph().edgeWeight("rain", "flooding")

        assertEquals(0.9, weight)
        assertEquals(1, localBuilder.getGraph().numberOfEdges())
    }

    /**
     * Verifies that mutating a returned graph snapshot does not affect builder state.
     */
    @Test
    fun testGetGraphReturnsDefensiveCopy() {
        val snapshot = builder.getGraph()
        val originalEdgeCount = snapshot.numberOfEdges()

        snapshot.addEdge("rogue-cause", "rogue-effect", 1.0)

        assertEquals(originalEdgeCount + 1, snapshot.numberOfEdges())
        assertEquals(originalEdgeCount, builder.getGraph().numberOfEdges())
        assertTrue(builder.describeGraph().contains("rogue-cause").not())
    }

    private fun hasRelation(
        cause: String,
        effect: String,
        targetBuilder: CausalGraphBuilder = builder,
    ): Boolean {
        val graph = targetBuilder.getGraph()
        val nodeText = targetBuilder.nodeText
        return graph.edges().any { edge ->
            val fromText = nodeText[edge.from] ?: edge.from
            val toText = nodeText[edge.to] ?: edge.to
            fromText.equals(cause, ignoreCase = true) && toText.equals(effect, ignoreCase = true)
        }
    }

    @Test
    fun cancelledQueryEmbeddingPropagatesToTheCaller() {
        val encoder = mockk<EmbeddingModel>()
        val cancelled = CancellationException("query cancelled")
        every { encoder.encode("query") } throws cancelled
        val graph = CausalGraphBuilder(embeddingModel = encoder)
        val failure =
            assertFailsWith<CancellationException> {
                CausalPathRetriever(graph).retrieveNodes("query", 5, 0.5, mapOf("rain" to doubleArrayOf(1.0)))
            }
        assertSame(cancelled, failure)
    }
}
