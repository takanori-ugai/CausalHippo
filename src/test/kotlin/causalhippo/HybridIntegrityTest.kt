package causalhippo

import causalrag.causalgraph.builder.CausalGraphBuilder
import causalrag.causalgraph.graph.DirectedGraph
import causalrag.causalgraph.retriever.CausalContextPath
import causalrag.causalgraph.retriever.CausalDiscovery
import causalrag.causalgraph.retriever.CausalPathRetriever
import causalrag.generator.llm.LLMInterface
import causalrag.generator.promptbuilder.PromptBuilder
import causalrag.retriever.HybridRetriever
import causalrag.retriever.SemanticRetriever
import hipporag.config.BaseConfig
import hipporag.embeddingmodel.BaseEmbeddingModel
import hipporag.embeddingmodel.EmbeddingModelFactory
import hipporag.embeddingmodel.getEmbeddingModel
import hipporag.graph.SimpleGraph
import hipporag.llm.getLlm
import hipporag.utils.LlmResult
import hipporag.utils.computeMdHashId
import io.mockk.every
import io.mockk.mockk
import io.mockk.mockkConstructor
import io.mockk.mockkStatic
import io.mockk.unmockkConstructor
import io.mockk.unmockkStatic
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.jsonObject
import shared.chunking.countTokensWithJTokKit
import java.nio.file.Files
import java.nio.file.Path
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFails
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class HybridIntegrityTest {
    private val first = "Rainfall causes river flooding."
    private val second = "River flooding causes soil erosion."
    private val third = "Heat causes ice melting."

    @Test
    fun adaptiveWeightsMatchThePublishedEquations() {
        val graph = mockk<CausalPathRetriever>()
        val semantic = mockk<SemanticRetriever>()
        every { semantic.searchWithScores(any(), any()) } returns listOf("rain causes flooding" to 0.8, "weather" to 0.6)
        every { graph.retrievePathNodeLabels(any()) } returns listOf("rain", "flooding")
        every { graph.retrievePaths(any(), any(), any(), any()) } returns listOf(listOf("rain", "flooding"))
        every { graph.retrieveNodes(any(), any(), any()) } returns listOf("rain" to 1.0, "flooding" to 0.5)
        val retriever =
            HybridRetriever(
                semanticRetriever = semantic,
                graphRetriever = graph,
                semanticWeight = 0.4,
                causalWeight = 0.5,
                bm25Weight = 0.1,
                dynamicWeightingEnabled = true,
                confidenceBasedSwitchEnabled = true,
                twoPassAdaptiveEnabled = true,
            )
        val details = retriever.retrieveWithDetails("rain", topK = 1).single()["details"] as Map<*, *>
        // One path, full node coverage and ambiguity 0.5. Confidence is 1/3 and mean alignment is 1/2.
        val logit = 2.0 / 3.0 + 2.0 - 1.5 * 0.5 - 0.5
        val gated = 0.9 / (1.0 + kotlin.math.exp(-logit))
        val expected = 0.3 * gated / 3.0 + 0.7 * 0.9 * 0.5
        assertEquals(expected, details["causal_weight"] as Double, 1e-12)
        assertEquals(0.9 - expected, details["semantic_weight"] as Double, 1e-12)
        assertEquals(0.1, details["bm25_weight"])
    }

    @Test
    fun phaseFourCountsSharedDirectedEdgesOnceAndAveragesOnlyFirstPassLeaders() {
        val semantic = mockk<SemanticRetriever>()
        val leader = "Rain causes flooding."
        every { semantic.searchWithScores(any(), any()) } returns listOf(leader to 1.0, "Weather report." to 0.8)
        val nodes = listOf("rain", "flooding", "erosion")
        val paths = listOf(nodes.take(2), nodes)
        for (sampleSize in 1..2) {
            val retriever =
                HybridRetriever(
                    semanticRetriever = semantic,
                    graphRetriever = mockk(),
                    semanticWeight = 0.4,
                    causalWeight = 0.5,
                    bm25Weight = 0.1,
                    minCausalMatches = 0,
                    twoPassAdaptiveEnabled = true,
                    twoPassTopKMultiplier = sampleSize,
                    predicateEvidenceMatcher = ::supportsDirectedRelation,
                    causalDiscovery = { _, _ -> CausalDiscovery(nodes, paths, emptyList()) },
                )
            val result = retriever.retrieveWithDetails("rain", 1).single()
            assertEquals(leader, result["passage"])
            val details = result["details"] as Map<*, *>
            val diagnostics = details["weight_diagnostics"] as Map<*, *>
            assertEquals(0.5, details["path_score"])
            val agreement = (0.7 * 2 / 3 + 0.3 / 2) / sampleSize
            val target = 0.9 * agreement
            val adapted = 0.5 + 0.7 * (target - 0.5)
            assertEquals(agreement, diagnostics["two_pass_causal_agreement"] as Double, 1e-12)
            assertEquals(target, diagnostics["two_pass_target_causal_weight"] as Double, 1e-12)
            assertEquals(adapted, details["causal_weight"] as Double, 1e-12)
            assertEquals(0.9 - adapted, details["semantic_weight"] as Double, 1e-12)
            assertEquals(0.1, details["bm25_weight"])
        }
    }

    @Test
    fun phaseTwoUsesOneDiscoveryAndKeepsTheLexicalBudgetFixed() {
        val graph = DirectedGraph()
        val effects = listOf("flooding", "erosion", "landslide", "runoff")
        effects.forEach { graph.addEdge("rainfall", it, 1.0) }
        val builder = mockk<CausalGraphBuilder>()
        val encoder = mockk<causalrag.utils.EmbeddingModel>()
        every { builder.retrievalGraph } returns graph
        every { builder.getGraph() } returns graph
        every { builder.edgeRelations(any(), any()) } returns emptySet()
        every { builder.getEncoder() } returns encoder
        every { encoder.encode("weather") } returns doubleArrayOf(1.0, 0.0)
        every { builder.nodeText } returns emptyMap()
        every { builder.nodeEmbeddings } returns
            mapOf("rainfall" to doubleArrayOf(0.8, 0.6), "erosion" to doubleArrayOf(0.4, kotlin.math.sqrt(0.84)))
        val paths = CausalPathRetriever(builder, restrictToExpandedSubgraph = true)
        val semantic = mockk<SemanticRetriever>()
        every { semantic.searchWithScores(any(), any()) } returns listOf("Rainfall reported" to 0.9, "Rainfall and flooding" to 0.7)
        val retriever =
            HybridRetriever(
                semanticRetriever = semantic,
                graphRetriever = paths,
                semanticWeight = 0.9,
                causalWeight = 0.9,
                bm25Weight = 0.2,
                dynamicWeightingEnabled = true,
                gatingPathScale = 4.0,
                causalDiscovery = paths::discoverForWeighting,
            )
        val details = retriever.retrieveWithDetails("weather", 2).first().getValue("details") as Map<*, *>
        val diagnostics = details["weight_diagnostics"] as Map<*, *>
        assertEquals(4, diagnostics["path_count"])
        assertEquals(1.0, diagnostics["path_count_norm"])
        assertEquals(2.0 / 5, diagnostics["node_coverage"])
        assertEquals(0.5, diagnostics["ambiguity"] as Double, 1e-12)
        val causal = 0.8 / (1.0 + kotlin.math.exp(-(2.0 + 2.0 * 2 / 5 - 1.5 * 0.5 - 0.5)))
        assertEquals(causal, details["causal_weight"] as Double, 1e-12)
        assertEquals(0.8 - causal, details["semantic_weight"] as Double, 1e-12)
        assertEquals(0.2, details["bm25_weight"])
        io.mockk.verify(exactly = 1) { encoder.encode("weather") }
    }

    @Test
    fun phaseTwoStillUsesTheRelativeSeedMarginAtSmallPositiveScores() {
        val graph = mockk<CausalPathRetriever>()
        val semantic = mockk<SemanticRetriever>()
        every { semantic.searchWithScores(any(), any()) } returns listOf("unrelated passage" to 0.7)
        every { graph.retrievePathNodeLabels(any()) } returns emptyList()
        every { graph.retrievePaths(any(), any(), any(), any()) } returns emptyList()
        val retriever =
            HybridRetriever(
                semanticRetriever = semantic,
                graphRetriever = graph,
                bm25Weight = 0.1,
                dynamicWeightingEnabled = true,
                minCausalMatches = 0,
                cacheResults = false,
            )
        for ((scores, expectedAmbiguity) in listOf(
            listOf(1e-12, 5e-13) to 0.5,
            listOf(0.8, 0.8) to 1.0,
            emptyList<Double>() to 1.0,
            listOf(0.6) to 0.4,
        )) {
            every { graph.retrieveNodes("query", 2, 0.0) } returns scores.mapIndexed { index, score -> "seed $index" to score }
            val details = retriever.retrieveWithDetails("query", 1).single()["details"] as Map<*, *>
            val diagnostics = details["weight_diagnostics"] as Map<*, *>
            assertEquals(expectedAmbiguity, diagnostics["ambiguity"] as Double, 1e-12)
            val causal = 0.9 / (1.0 + kotlin.math.exp(1.5 * expectedAmbiguity + 0.5))
            assertEquals(causal, details["causal_weight"] as Double, 1e-12)
        }
    }

    @Test
    fun phaseThreeTransfersOnlyTheUnconfirmedCausalWeightToSemanticRetrieval() {
        val semantic = mockk<SemanticRetriever>()
        every { semantic.searchWithScores(any(), any()) } returns listOf("candidate" to 0.9)
        val nodes = listOf("rain", "runoff", "flood", "erosion", "damage", "delay", "loss")
        val paths = listOf(listOf("rain", "runoff"), listOf("rain", "flood"), listOf("runoff", "flood"), listOf("flood", "damage"))
        for ((counts, expectedConfidence) in listOf(
            (0 to 0) to 0.0,
            (2 to 1) to (1.0 / 3),
            (6 to 1) to (2.0 / 3),
            (3 to 3) to 0.75,
            (7 to 4) to 1.0,
        )) {
            val retriever =
                HybridRetriever(
                    semanticRetriever = semantic,
                    graphRetriever = mockk(),
                    semanticWeight = 0.4,
                    causalWeight = 0.5,
                    bm25Weight = 0.1,
                    minCausalMatches = 0,
                    confidenceBasedSwitchEnabled = true,
                    causalDiscovery = { _, limit ->
                        CausalDiscovery(nodes.take(counts.first), paths.take(counts.second).take(limit), emptyList())
                    },
                )
            val details = retriever.retrieveWithDetails("query", 1).single()["details"] as Map<*, *>
            val diagnostics = details["weight_diagnostics"] as Map<*, *>
            assertEquals(expectedConfidence, diagnostics["causal_confidence"] as Double, 1e-12)
            assertEquals(0.5 * expectedConfidence, details["causal_weight"] as Double, 1e-12)
            assertEquals(0.4 + 0.5 * (1.0 - expectedConfidence), details["semantic_weight"] as Double, 1e-12)
            assertEquals(0.1, details["bm25_weight"])
        }
    }

    @Test
    fun phaseThreeCanSaturateAboveThePhaseTwoPathLimit() {
        val semantic = mockk<SemanticRetriever>()
        every { semantic.searchWithScores(any(), any()) } returns listOf("rain" to 1.0)
        val effects = listOf("runoff", "flood", "erosion", "damage", "delay")
        for (dynamic in listOf(false, true)) {
            val retriever =
                HybridRetriever(
                    semanticRetriever = semantic,
                    graphRetriever = mockk(),
                    minCausalMatches = 0,
                    confidencePathTarget = 4.5,
                    confidenceBasedSwitchEnabled = true,
                    dynamicWeightingEnabled = dynamic,
                    causalDiscovery = { _, limit ->
                        CausalDiscovery(listOf("rain") + effects, effects.take(limit).map { listOf("rain", it) }, listOf(1.0, 0.5))
                    },
                )
            val details = retriever.retrieveWithDetails("query", 1).single()["details"] as Map<*, *>
            val diagnostics = details["weight_diagnostics"] as Map<*, *>
            assertEquals(1.0, diagnostics["causal_path_confidence"])
            assertEquals(1.0, diagnostics["causal_confidence"])
        }
    }

    @Test
    fun causalEvidenceUsesConnectedNodesInTheTwoHopNeighborhood() {
        val graph = DirectedGraph()
        graph.addEdge("rain", "flood", 1.0)
        graph.addEdge("flood", "erosion", 1.0)
        graph.addEdge("erosion", "outside", 1.0)
        graph.addEdge("isolated", "isolated", 1.0)
        val vector = doubleArrayOf(1.0, 0.0)
        val builder = mockk<CausalGraphBuilder>()
        every { builder.retrievalGraph } returns graph
        every { builder.getGraph() } returns graph
        every { builder.edgeRelations(any(), any()) } returns emptySet()
        every { builder.nodeText } returns emptyMap()
        every { builder.nodeEmbeddings } returns mapOf("rain" to vector, "isolated" to vector)
        every { builder.getEncoder() } returns mockk { every { encode("query") } returns vector }
        val retriever = CausalPathRetriever(builder, restrictToExpandedSubgraph = true)

        assertEquals(setOf("rain", "flood", "erosion"), retriever.retrievePathNodes("query").toSet())
        assertEquals(
            listOf(listOf("rain", "flood"), listOf("rain", "flood", "erosion")),
            retriever.retrievePaths("query"),
        )
        assertTrue(retriever.retrievePaths("query", maxPaths = 0).isEmpty())
    }

    @Test
    fun centroidExpansionKeepsConnectedParaphrasesWithoutInflatingCoverageOrPathDepth() {
        val graph = DirectedGraph()
        graph.addEdge("quiet hours", "less noise", 1.0)
        graph.addEdge("less noise", "fewer complaints", 1.0)
        graph.addEdge("quiet hours", "fewer complaints", 1.0)
        graph.addEdge("fewer complaints", "rest", 1.0)
        graph.addEdge("paraphrase", "less noise", 1.0)
        graph.addEdge("boundary", "less noise", 1.0)
        graph.addEdge("unrelated pair A", "unrelated pair B", 1.0)
        val labels = listOf("quiet hours", "paraphrase", "boundary", "unrelated pair A", "unrelated pair B")
        val embeddings =
            labels.associateWith {
                when (it) {
                    "quiet hours" -> doubleArrayOf(0.0, 1.0)
                    "boundary" -> doubleArrayOf(-0.6, 0.8)
                    else -> doubleArrayOf(-0.28, 0.96)
                }
            }
        val builder = mockk<CausalGraphBuilder>()
        every { builder.retrievalGraph } returns graph
        every { builder.getGraph() } returns graph
        every { builder.edgeRelations(any(), any()) } returns emptySet()
        every { builder.nodeText } returns emptyMap()
        every { builder.nodeEmbeddings } returns embeddings
        every { builder.getEncoder() } returns mockk { every { encode("query") } returns doubleArrayOf(1.0, 1.0) }
        val retriever = CausalPathRetriever(builder, restrictToExpandedSubgraph = true)
        assertEquals(
            setOf("quiet hours", "less noise", "fewer complaints", "rest", "paraphrase"),
            retriever.retrievePathNodes("query").toSet(),
        )
        val paths = retriever.retrievePaths("query", maxPaths = 20, maxPathLength = 4)
        assertTrue(listOf("quiet hours", "fewer complaints", "rest") in paths)
        assertTrue(paths.all { it.size <= 3 && it.first() == "quiet hours" })
    }

    @Test
    fun configuredHopLimitControlsUpstreamDiscoveryFromAnEffectSeed() =
        fixture { config, hippo, _ ->
            every { anyConstructed<LLMInterface>().generate(any(), any(), any(), any(), any(), any()) } returns
                """[{"cause":"storm","effect":"flooding"},{"cause":"flooding","effect":"erosion"},{"cause":"erosion","effect":"damage"}]"""
            val pipeline = CausalHippoPipeline(configPath = config, hippoConfig = hippo)
            pipeline.index(listOf("Storms ultimately causes damage."))
            val path = listOf("storm", "flooding", "erosion", "damage")
            val configFile = Path.of(config)
            val original = Files.readString(configFile)
            for (hops in 0..3) {
                Files.writeString(configFile, original.trimEnd().removeSuffix("}") + ""","causalDiscoveryHops":$hops}""")
                val reopened = CausalHippoPipeline(configPath = config, hippoConfig = hippo)
                val paths = reopened.retrieveCausalPaths("damage", maxPaths = 10)
                assertEquals((1..hops).map { path.takeLast(it + 1) }, paths)
            }
        }

    @Test
    fun causalIndexUsesOnlyDirectedOpenIeEvidenceAndRetainsPredicatesOnRestart() =
        fixture { config, hippo, _ ->
            val pipeline = CausalHippoPipeline(configPath = config, hippoConfig = hippo)
            val short = "A阻害B"
            every { anyConstructed<LLMInterface>().generate(match { short in it }, 0.0, any(), any(), true, true) } returns
                """[{"cause":"A","relation":"inhibits","effect":"B","confidence":0.93}]"""
            pipeline.index(listOf(first, short))
            val reopened = CausalHippoPipeline(configPath = config, hippoConfig = hippo)
            val graph = reopened.graphBuilder
            assertEquals(1, graph.getGraph().numberOfEdges())
            assertEquals(0.93, graph.getGraph().edgeWeight("A", "B"))
            assertEquals(setOf("inhibits"), graph.edgeRelations("A", "B"))
            assertEquals(32, graph.getEmbedding("A")?.size)
            assertEquals(setOf(first, short), reopened.hippoRag.indexedPassages().toSet())
        }

    @Test
    fun semanticFactsLinkPassagesAndEntitiesWithoutBecomingCausalEdges() =
        fixture { config, hippo, _ ->
            every { getLlm(any()) } returns
                mockk {
                    every { infer(any()) } returns
                        LlmResult("""{"named_entities":["Paris","France"],"triples":[["Paris","capital of","France"]]}""", emptyMap())
                }
            val pipeline = CausalHippoPipeline(configPath = config, hippoConfig = hippo)
            val passage = "Paris is the capital of France."
            pipeline.index(listOf(passage))

            val workingDir = HybridIndexFiles(pipeline.hippoRag.globalConfig).workingDir
            val semanticEdges = SimpleGraph.load(workingDir.resolve("graph.json").toFile()).edgeKeys()
            val paris = computeMdHashId("paris", prefix = "entity-")
            val france = computeMdHashId("france", prefix = "entity-")
            val chunk = computeMdHashId(passage, prefix = "chunk-")
            assertTrue(paris to france in semanticEdges || france to paris in semanticEdges)
            assertTrue(chunk to paris in semanticEdges || paris to chunk in semanticEdges)
            assertTrue(
                pipeline.graphBuilder
                    .getGraph()
                    .edges()
                    .isEmpty(),
            )
            assertEquals(passage, pipeline.bm25Retriever.retrieve("Paris", 1).single()["passage"])
        }

    @Test
    fun indexesOneCorpusAcrossIncrementalWritesAndReplacement() =
        fixture { config, hippo, _ ->
            val pipeline = CausalHippoPipeline(configPath = config, hippoConfig = hippo)
            pipeline.index(listOf(first))
            pipeline.index(listOf(second))
            assertTrue(pipeline.bm25Retriever.retrieve("rainfall", topK = 5).any { it["passage"] == first })
            pipeline.reindex(listOf(third))
            assertEquals(
                listOf(third),
                pipeline.hippoRag
                    .retrieveDpr(listOf("query"))
                    .first
                    .single()
                    .docs,
            )
        }

    @Test
    fun failedReplacementKeepsPreviousCorpus() =
        fixture { config, hippo, encoder ->
            val pipeline = CausalHippoPipeline(configPath = config, hippoConfig = hippo)
            pipeline.index(listOf(first))
            every { encoder.batchEncode(match { third in it }, any(), any()) } throws IllegalStateException("encoder unavailable")
            assertFails { pipeline.reindex(listOf(third)) }
            assertEquals(
                listOf(first),
                pipeline.hippoRag
                    .retrieveDpr(listOf("query"))
                    .first
                    .single()
                    .docs,
            )
            assertTrue(pipeline.bm25Retriever.retrieve("rainfall", topK = 5).isNotEmpty())
        }

    @Test
    fun rejectsSnapshotSaveOverLiveIndex() =
        fixture { config, hippo, _ ->
            val rag = CausalHippoRAG(configPath = config, hippoConfig = hippo)
            rag.upsert(first)
            val live = Files.list(Path.of(hippo.saveDir)).use { paths -> paths.filter(Files::isDirectory).findFirst().orElseThrow() }
            assertFails { rag.saveGraph(live.toString()) }
            assertTrue(Files.isRegularFile(live.resolve("graph.json")))
        }

    @Test
    fun fusesIdenticalPassagesDespiteDifferentHippoChunkSettings() =
        fixture { config, hippo, _ ->
            val pipeline = CausalHippoPipeline(configPath = config, hippoConfig = hippo.copy(preprocessChunkMaxTokenSize = 2))
            pipeline.index(listOf(first))
            assertEquals(
                listOf(first),
                pipeline.hippoRag
                    .retrieveDpr(listOf("query"))
                    .first
                    .single()
                    .docs,
            )
        }

    @Test
    fun configuredCausalGraphSurvivesIncrementalIndexAndSnapshotRestore() =
        fixture { config, hippo, _ ->
            val seed = Path.of(config).resolveSibling("seed.json")
            Files.writeString(seed, """{"edges":[{"from":"drainage","to":"flooding","weight":0.9,"relations":["prevents"]}]}""")
            val cfg = Path.of(config)
            writeConfigOverride(cfg, cfg, "graphPath", seed.toString())
            val pipeline = CausalHippoPipeline(configPath = config, hippoConfig = hippo)
            assertEquals(setOf("prevents"), pipeline.graphBuilder.edgeRelations("drainage", "flooding"))
            Files.delete(seed)
            pipeline.index(listOf(first, second))
            assertEquals(setOf("prevents"), pipeline.graphBuilder.edgeRelations("drainage", "flooding"))
            val ranking = pipeline.hybridRetriever.retrieveWithScores("rainfall", 5)
            assertEquals(2, ranking.size)
            val snapshot = cfg.resolveSibling("snapshot")
            pipeline.saveSnapshot(snapshot)
            pipeline.reindex(listOf(third))
            pipeline.loadSnapshot(snapshot)
            val reopened = CausalHippoPipeline(configPath = config, hippoConfig = hippo)
            assertEquals(setOf("prevents"), reopened.graphBuilder.edgeRelations("drainage", "flooding"))
            assertEquals(listOf(first, second), reopened.hippoRag.indexedPassages())
            assertEquals(ranking, reopened.hybridRetriever.retrieveWithScores("rainfall", 5))
            assertEquals(first, reopened.bm25Retriever.retrieve("rainfall", 1).single()["passage"])
        }

    @Test
    fun snapshotCarriesInMemoryOpenieAcrossGeneratorRename() =
        fixture { config, hippo, _ ->
            val source = CausalHippoPipeline(configPath = config, hippoConfig = hippo.copy(saveOpenie = false))
            source.index(listOf(first))
            source.index(listOf(second))
            val snapshot = Path.of(config).resolveSibling("provenance")
            source.saveSnapshot(snapshot)
            val original = Files.readString(snapshot.resolve("openie_results_ner_test.json"))
            assertTrue(first in original && second in original)
            val other = Path.of(config).resolveSibling("other-generator.json")
            writeConfigOverride(Path.of(config), other, "modelName", "renamed")
            val target = CausalHippoPipeline(configPath = other.toString(), hippoConfig = hippo)
            target.loadSnapshot(snapshot)
            assertEquals(original, Files.readString(Path.of(hippo.saveDir).resolve("openie_results_ner_renamed.json")))
            assertEquals(listOf(first, second), target.hippoRag.indexedPassages())
        }

    @Test
    fun restoredOpenieSurvivesAppendRestartAndSecondSnapshot() =
        fixture { config, hippo, _ ->
            val settings = hippo.copy(saveOpenie = false)
            val pipeline = CausalHippoPipeline(configPath = config, hippoConfig = settings)
            val snapshot = Path.of(config).resolveSibling("snapshot")
            pipeline.index(listOf(first))
            pipeline.saveSnapshot(snapshot)
            pipeline.loadSnapshot(snapshot)
            pipeline.index(listOf(second))
            val reopened = CausalHippoPipeline(configPath = config, hippoConfig = settings)
            reopened.saveSnapshot(snapshot)
            reopened.loadSnapshot(snapshot)
            assertEquals(listOf(first, second), reopened.hippoRag.indexedPassages())
        }

    @Test
    fun endpointChangeRejectsSnapshotWithSameModelName() =
        fixture { config, hippo, _ ->
            val source = CausalHippoPipeline(configPath = config, hippoConfig = hippo.copy(embeddingBaseUrl = "http://first.test"))
            source.index(listOf(first))
            val snapshot = Path.of(config).resolveSibling("snapshot")
            source.saveSnapshot(snapshot)
            val other = CausalHippoPipeline(configPath = config, hippoConfig = hippo.copy(embeddingBaseUrl = "http://second.test"))
            assertTrue(assertFails { other.loadSnapshot(snapshot) }.message.orEmpty().contains("endpoint"))
        }

    @Test
    fun embeddingFactoryReceivesDedicatedCredential() =
        fixture { config, hippo, encoder ->
            val path = Path.of(config)
            writeConfigOverride(path, path, "llmApiKey", "chat-test")
            writeConfigOverride(path, path, "embeddingApiKey", "embedding-test")
            val factory = getEmbeddingModel()
            val received = mutableListOf<BaseConfig>()
            every { factory.create(capture(received), any()) } returns encoder
            CausalHippoPipeline(configPath = config, hippoConfig = hippo).index(listOf(first))
            assertTrue(received.isNotEmpty())
            assertTrue(received.all { it.openAiApiKey == "embedding-test" })
        }

    @Test
    fun restoresSnapshotsFromBeforeHippoModelMetadataWasRecorded() =
        fixture { config, hippo, _ ->
            val pipeline = CausalHippoPipeline(configPath = config, hippoConfig = hippo)
            pipeline.index(listOf(first))
            val snapshot = Path.of(config).resolveSibling("legacy")
            pipeline.saveSnapshot(snapshot)
            Files.delete(snapshot.resolve("hippo_metadata.json"))
            val manifest = snapshot.resolve("manifest.json")
            val digests = Json.decodeFromString<Map<String, String>>(Files.readString(manifest))
            Files.writeString(manifest, Json.encodeToString(digests - "hippo_metadata.json"))
            pipeline.reindex(listOf(second))
            pipeline.loadSnapshot(snapshot)
            assertEquals(listOf(first), pipeline.hippoRag.indexedPassages())
            assertEquals(first, pipeline.bm25Retriever.retrieve("rainfall", 1).single()["passage"])
            val other = Path.of(config).resolveSibling("legacy-other-model.json")
            writeConfigOverride(Path.of(config), other, "embeddingModel", "other")
            val target = CausalHippoPipeline(configPath = other.toString(), hippoConfig = hippo)
            assertFails { target.loadSnapshot(snapshot) }
        }

    @Test
    fun restoreRejectsAnotherEmbeddingSpaceWithoutReplacingLivePassages() =
        fixture { config, hippo, _ ->
            val source = CausalHippoPipeline(configPath = config, hippoConfig = hippo)
            source.index(listOf(first))
            val snapshot = Path.of(config).resolveSibling("model-snapshot")
            source.saveSnapshot(snapshot)
            val other = Path.of(config).resolveSibling("other.json")
            writeConfigOverride(Path.of(config), other, "embeddingModel", "other")
            val target = CausalHippoPipeline(configPath = other.toString(), hippoConfig = hippo)
            target.index(listOf(second))
            assertFails { target.loadSnapshot(snapshot) }
            assertEquals(listOf(second), target.hippoRag.indexedPassages())
            Files.delete(snapshot.resolve("manifest.json"))
            assertTrue(assertFails { target.loadSnapshot(snapshot) }.message.orEmpty().contains("manifest"))
            assertEquals(listOf(second), target.hippoRag.indexedPassages())
        }

    @Test
    fun restoreReadsPublishedHippoGraphEvenWithForceIndexFromScratch() =
        fixture { config, hippo, _ ->
            val pipeline = CausalHippoPipeline(configPath = config, hippoConfig = hippo.copy(forceIndexFromScratch = true))
            pipeline.index(listOf(first))
            val snapshot = Path.of(config).resolveSibling("forced")
            pipeline.saveSnapshot(snapshot)
            pipeline.reindex(listOf(second))
            pipeline.loadSnapshot(snapshot)
            val graph = snapshot.resolveSibling("restored-graph.json").toFile()
            pipeline.hippoRag.writeCheckpointGraph(graph)
            assertEquals(listOf(computeMdHashId(first, "chunk-")), SimpleGraph.load(graph).vertexNames())
        }

    @Test
    fun rejectsCorruptCausalSnapshotWithoutReplacingLiveIndex() =
        fixture { config, hippo, _ ->
            val rag = CausalHippoRAG(configPath = config, hippoConfig = hippo)
            rag.upsert(first)
            val snapshot = Path.of(hippo.saveDir).resolveSibling("snapshot")
            rag.saveGraph(snapshot.toString())
            rag.upsert(second)
            val previous = rag.inspectGraph()
            Files.writeString(snapshot.resolve("causal_graph.json"), "invalid")
            assertFails { rag.loadGraph(snapshot.toString()) }
            assertEquals(previous, rag.inspectGraph())
        }

    @Test
    fun rejectsCausalGraphFromAnotherSnapshot() =
        fixture { config, hippo, _ ->
            val rag = CausalHippoRAG(configPath = config, hippoConfig = hippo)
            rag.upsert(first)
            val firstSnapshot = Path.of(hippo.saveDir).resolveSibling("snapshot-a")
            rag.saveGraph(firstSnapshot.toString())
            rag.upsert(second)
            val secondSnapshot = firstSnapshot.resolveSibling("snapshot-b")
            rag.saveGraph(secondSnapshot.toString())
            val previous = rag.inspectGraph()
            Files.copy(
                secondSnapshot.resolve("causal_graph.json"),
                firstSnapshot.resolve("causal_graph.json"),
                java.nio.file.StandardCopyOption.REPLACE_EXISTING,
            )
            val failure = assertFails { rag.loadGraph(firstSnapshot.toString()) }
            assertTrue(failure.message.orEmpty().contains("manifest"))
            assertEquals(previous, rag.inspectGraph())
        }

    @Test
    fun failedSnapshotInitializationRestoresBothIndexes() =
        fixture { config, hippo, _ ->
            val rag = CausalHippoRAG(configPath = config, hippoConfig = hippo)
            rag.upsert(first)
            val snapshot = Path.of(hippo.saveDir).resolveSibling("rollback")
            rag.saveGraph(snapshot.toString())
            rag.upsert(second)
            val before = rag.inspectGraph()
            val originalFactory = getEmbeddingModel()
            val failingFactory = mockk<EmbeddingModelFactory>()
            every { failingFactory.create(any(), any()) } throws IllegalStateException("injected initialization failure")
            every { getEmbeddingModel() } returns failingFactory

            val error = assertFails { rag.loadGraph(snapshot.toString()) }
            assertEquals("injected initialization failure", error.message)
            assertEquals(before, rag.inspectGraph())
            every { getEmbeddingModel() } returns originalFactory
            assertEquals(before, CausalHippoRAG(configPath = config, hippoConfig = hippo).inspectGraph())
        }

    @Test
    fun freshEmptySnapshotCanReplaceACommittedIndex() =
        fixture { config, hippo, _ ->
            val rag = CausalHippoRAG(configPath = config, hippoConfig = hippo)
            val snapshot = Path.of(hippo.saveDir).resolveSibling("empty")
            rag.saveGraph(snapshot.toString())
            assertTrue(Files.isRegularFile(snapshot.resolve("hippo_working_dir/graph.json")))
            rag.upsert(first)
            rag.loadGraph(snapshot.toString())
            val result = rag.query("rainfall", CausalHippoQueryParam(onlyNeedCausalPaths = true))
            assertTrue(result.causalPaths.isEmpty())
            assertTrue(result.context.isEmpty())
        }

    @Test
    fun restoredCorpusCanBeReplacedAfterRestart() =
        fixture { config, hippo, _ ->
            val rag = CausalHippoRAG(configPath = config, hippoConfig = hippo)
            rag.upsert(first)
            val snapshot = Path.of(hippo.saveDir).resolveSibling("snapshot")
            rag.saveGraph(snapshot.toString())
            rag.upsert(second)
            rag.loadGraph(snapshot.toString())
            val restarted = CausalHippoPipeline(configPath = config, hippoConfig = hippo)
            assertEquals(listOf(first), restarted.hippoRag.indexedPassages())
            assertTrue(restarted.bm25Retriever.retrieve("rainfall", 3).isNotEmpty())
            restarted.reindex(listOf(third))
            assertEquals(listOf(third), restarted.hippoRag.indexedPassages())
        }

    @Test
    fun reportedCausalExtractionFailureCanBeRetried() =
        fixture { config, hippo, _ ->
            val pipeline = CausalHippoPipeline(configPath = config, hippoConfig = hippo)
            pipeline.index(listOf(first))
            mockkConstructor(CausalGraphBuilder::class)
            try {
                every { anyConstructed<CausalGraphBuilder>().lastIndexingReport } returns
                    shared.rag.IndexingReport(listOf(shared.rag.IndexingFailure("causal", "0", "temporary failure")))
                every { anyConstructed<CausalGraphBuilder>().indexDocuments(match { second in it }, any()) } returns 0
                pipeline.index(listOf(second))
                assertTrue(pipeline.lastIndexingReport.failures.isNotEmpty())
            } finally {
                unmockkConstructor(CausalGraphBuilder::class)
            }
            pipeline.index(listOf(second))
            assertTrue(pipeline.graphBuilder.hasCompletedPassage(second))
            assertEquals(setOf(first, second), pipeline.hippoRag.indexedPassages().toSet())
        }

    @Test
    fun failureAfterHippoIndexingKeepsAllCommittedRetrievalState() =
        fixture { config, hippo, _ ->
            val pipeline = CausalHippoPipeline(configPath = config, hippoConfig = hippo)
            pipeline.index(listOf(first))
            mockkConstructor(CausalGraphBuilder::class)
            try {
                every { anyConstructed<CausalGraphBuilder>().indexDocuments(match { second in it }, any()) } throws
                    IllegalStateException("causal encoder unavailable")
                assertFails { pipeline.index(listOf(second)) }
                assertEquals(listOf(first), pipeline.hippoRag.indexedPassages())
                assertEquals(listOf(first), CausalHippoPipeline(configPath = config, hippoConfig = hippo).hippoRag.indexedPassages())
            } finally {
                unmockkConstructor(CausalGraphBuilder::class)
            }
        }

    @Test
    fun nodeMentionMatchesPhraseWhitespaceAndUnsegmentedJapaneseText() {
        assertTrue(nodeMentionPattern("river flooding").containsMatchIn("recorded (river\nflooding)."))
        assertFalse(nodeMentionPattern("river flooding").containsMatchIn("driver flooding records"))
        assertTrue(nodeMentionPattern("豪雨").containsMatchIn("昨夜の豪雨で増水した"))
    }

    @Test
    fun rerankingDoesNotCountNodeLabelsInsideUnrelatedWords() =
        fixture { config, hippo, _ ->
            val fact = "Rain causes heat."
            val mention = "RAIN was recorded."
            val distractor = "Train timetables at the theater."
            every { anyConstructed<LLMInterface>().generate(any(), any(), any(), any(), any(), any()) } answers {
                if ("TEXT:\n$fact" in firstArg<String>()) """[{"cause":"rain","relation":"causes","effect":"heat"}]""" else "[]"
            }
            val pipeline =
                CausalHippoPipeline(
                    configPath = config,
                    hippoConfig = hippo,
                    semanticWeight = 0.0,
                    causalWeight = 1.0,
                    bm25Weight = 0.0,
                    dynamicWeightingEnabled = false,
                    confidenceBasedSwitchEnabled = false,
                    twoPassAdaptiveEnabled = false,
                )
            pipeline.index(listOf(fact, distractor, mention))
            assertEquals(listOf(fact, mention, distractor), pipeline.retrieveContext("rain", 3))
            val scores = pipeline.hybridRetriever.retrieveWithScores("rain", 3).toMap()
            assertEquals(1.0, scores[fact])
            assertEquals(0.35, scores[mention])
            assertEquals(0.0, scores[distractor])
        }

    @Test
    fun finalRetrievalPreservesAdaptiveRankingAndRespectsTopKAndUpdates() =
        fixture { config, hippo, _ ->
            val pipeline = CausalHippoPipeline(configPath = config, hippoConfig = hippo)
            val documents = listOf(first, second, third, "Sunlight causes plant growth.", "Cold causes water to freeze.")
            pipeline.index(documents)
            val query = "What causes flooding?"
            val firstResult = pipeline.hybridRetriever.retrieveWithDetails(query, 1)
            val details = firstResult.single().getValue("details") as Map<*, *>
            val diagnostics = details["weight_diagnostics"] as Map<*, *>
            assertEquals("dynamic", diagnostics["mode"])
            assertEquals("enabled", diagnostics["confidence_switch"])
            assertEquals("enabled", diagnostics["two_pass_adaptive"])
            val expectedRanking = pipeline.hybridRetriever.retrieve(query, topK = 5)
            assertEquals(5, expectedRanking.size)
            assertEquals(expectedRanking, pipeline.retrieveContext(query, topK = 5))
            pipeline.index(listOf("Wind causes waves."))
            assertEquals(6, pipeline.retrieveContext(query, topK = 6).size)
        }

    @Test
    fun multilineQuestionReachesBothEncodersAndTheAnswerPromptVerbatim() =
        fixture { config, hippo, encoder ->
            val question = "  なぜ洪水？\nWhy rainfall?  "
            every { anyConstructed<LLMInterface>().generate(any(), any(), any(), any(), any(), any()) } answers {
                if ("TEXT:\n" in firstArg<String>()) """[{"cause":"rainfall","relation":"causes","effect":"flooding"}]""" else "answer"
            }
            val pipeline = CausalHippoPipeline(configPath = config, hippoConfig = hippo)
            pipeline.index(listOf(first))
            val result = pipeline.runWithContext(question)
            assertEquals(listOf(first), result.context)
            io.mockk.verify { encoder.batchEncode(listOf(question), null, true) }
            io.mockk.verify { encoder.batchEncode(listOf(question), hipporag.prompts.getQueryInstruction("query_to_passage"), true) }
            io.mockk.verify {
                anyConstructed<LLMInterface>().generate(
                    match { "Question: $question\n" in it },
                    any(),
                    any(),
                    any(),
                    any(),
                    any(),
                )
            }
            val details =
                pipeline.hybridRetriever
                    .retrieveWithDetails(question)
                    .single()
                    .getValue("details") as Map<*, *>
            assertTrue(details["bm25_score"] as Double > 0.0)
        }

    @Test
    fun blankQuestionsReturnNoEvidenceAndSkipModelCalls() =
        fixture { config, hippo, encoder ->
            val pipeline = CausalHippoPipeline(configPath = config, hippoConfig = hippo)
            pipeline.index(listOf(first))
            io.mockk.clearMocks(encoder, answers = false)
            for (blank in listOf("", " \t\n　")) {
                assertTrue(pipeline.retrieveContext(blank).isEmpty())
                assertTrue(pipeline.retrieveCausalPaths(blank).isEmpty())
                val result = pipeline.runWithContext(blank)
                assertTrue(result.context.isEmpty() && result.causalPaths.isEmpty() && result.answer.isEmpty())
            }
            io.mockk.verify(exactly = 0) { encoder.batchEncode(any(), any(), any()) }
            io.mockk.verify(exactly = 0) {
                anyConstructed<LLMInterface>().generate(match { "Context passages:" in it }, any(), any(), any(), any(), any())
            }
        }

    @Test
    fun finalAnswerRequestsKeepGroundingInstructionsAndTheSelectedOutputFormat() =
        fixture { config, hippo, _ ->
            val question = "Does rain cause heat?"
            for ((style, ending) in listOf(
                "detailed" to "Answer (explain the causal relationships that lead to your conclusion):",
                "detailed_musique" to "Final answer:",
                "experiments" to "JSON response:",
            )) {
                val pipeline = CausalHippoPipeline(configPath = config, hippoConfig = hippo, templateStyle = style)
                pipeline.runWithContext(question)
                io.mockk.verify(exactly = 1) {
                    anyConstructed<LLMInterface>().generate(
                        match {
                            question in it && "correlation alone" in it && "unknown" in it && it.trimEnd().endsWith(ending)
                        },
                        0.0,
                        800,
                        false,
                        style == "experiments",
                        false,
                    )
                }
            }
        }

    @Test
    fun contextPreservesPreventiveRelationsInBothSummaryAndAnswerInputs() =
        fixture { config, hippo, _ ->
            val prompts = mutableListOf<String>()
            every { anyConstructed<LLMInterface>().generate(any(), any(), any(), any(), any(), any()) } answers {
                val prompt = firstArg<String>()
                prompts.add(prompt)
                if ("TEXT:\n" in prompt) """[{"cause":"drainage","relation":"prevents","effect":"flooding"}]""" else "Evidence."
            }
            val pipeline = CausalHippoPipeline(configPath = config, hippoConfig = hippo)
            pipeline.index(listOf("Drainage prevents flooding."))
            val discovery = pipeline.graphRetriever.discoverForWeighting("drainage", 1)
            val supportive = "Drainage prevents flooding."
            val contradictory = "Drainage causes flooding."
            val semantic = mockk<SemanticRetriever>()
            every { semantic.searchWithScores(any(), any()) } returns listOf(contradictory to 1.0, supportive to 1.0)
            val retriever =
                HybridRetriever(
                    semanticRetriever = semantic,
                    graphRetriever = pipeline.graphRetriever,
                    causalDiscovery = { _, _ -> discovery },
                    predicateEvidenceMatcher = ::supportsDirectedRelation,
                )
            val ranked = retriever.retrieveWithDetails("drainage", 2)
            assertEquals(listOf(supportive, contradictory), ranked.map { it["passage"] })
            assertEquals(listOf(1.0, 0.0), ranked.map { (it["details"] as Map<*, *>)["path_score"] })
            val ablation = pipeline.preparePrompt("drainage", 5, 1, summarize = false, rerank = false)
            assertTrue("drainage —[prevents]→ flooding" in ablation.text)
            val raw = pipeline.preparePrompt("drainage", 5, 1, summarize = false)
            assertEquals(listOf(listOf("drainage", "flooding")), raw.paths)
            val edge = "drainage —[prevents]→ flooding"
            assertTrue(edge in raw.text)
            prompts.clear()
            val answer = pipeline.runWithContext("drainage", 5, 1)
            assertEquals(raw.paths, answer.causalPaths)
            assertEquals(raw.passages, answer.context)
            io.mockk.verify(exactly = 1) {
                anyConstructed<LLMInterface>().generate(match { it.startsWith("Summarize") && edge in it }, 0.0, 150, false, false, false)
            }
            assertTrue(prompts.size >= 2 && prompts.all { edge in it })
            assertFalse(prompts.last().contains("Drainage leads to flooding", ignoreCase = true))
        }

    @Test
    fun generationReceivesOnlyTheReportedPaths() =
        fixture { config, hippo, _ ->
            val prompts = mutableListOf<String>()
            every { anyConstructed<LLMInterface>().generate(any(), any(), any(), any(), any(), any()) } answers {
                val prompt = firstArg<String>()
                prompts.add(prompt)
                when {
                    "TEXT:\n$first" in prompt -> """[{"cause":"rainfall","relation":"causes","effect":"river flooding"}]"""
                    "TEXT:\n$second" in prompt -> """[{"cause":"river flooding","relation":"causes","effect":"soil erosion"}]"""
                    else -> "[]"
                }
            }
            val rag = CausalHippoRAG(configPath = config, hippoConfig = hippo)
            rag.upsert(listOf(first, second, third))
            val question = "What causes river flooding and soil erosion?"
            val result = rag.query(question, CausalHippoQueryParam(maxPaths = 1))
            val evidence = rag.query(question, CausalHippoQueryParam(maxPaths = 1, onlyNeedContext = true, onlyNeedCausalPaths = true))
            assertEquals(1, result.causalPaths.size)
            assertEquals(result.causalPaths, evidence.causalPaths)
            assertEquals(result.context, evidence.context)
            assertTrue(result.causalPaths.single().joinToString(" —[causes]→ ") in prompts.last())
        }

    @Test
    fun directedEvidenceDistinguishesPassiveNegationAndCooccurrence() {
        assertTrue(supportsDirectedRelation("Flooding was caused by rainfall.", "rainfall", "flooding"))
        assertTrue(supportsDirectedRelation("Rainfall causes flooding.", "rainfall", "flooding"))
        assertFalse(supportsDirectedRelation("Rainfall does not cause flooding.", "rainfall", "flooding"))
        assertFalse(supportsDirectedRelation("It is false that rainfall causes flooding.", "rainfall", "flooding"))
        assertFalse(supportsDirectedRelation("Rainfall and flooding were reported.", "rainfall", "flooding"))
        assertFalse(supportsDirectedRelation("Flooding causes rainfall.", "rainfall", "flooding"))
    }

    @Test
    fun contextBudgetCountsPredicateTextBeforeReportingPaths() {
        val builder = PromptBuilder()
        val passages = listOf(first, second)
        val query = "What affects flooding?"
        val nodes = listOf("rain", "flooding")
        val budget = countTokensWithJTokKit(builder.buildPrompt(query, passages, listOf(nodes)))
        val longEdge = CausalContextPath(nodes, "rain —[" + "qualifier ".repeat(budget) + "]→ flooding")
        val legacy = CausalContextPath(nodes)
        val context = builder.buildBudgetedContext(query, passages, listOf(longEdge, legacy), budget, summarize = false)
        assertEquals(passages, context.passages)
        assertEquals(listOf(nodes), context.paths)
        assertTrue("qualifier" !in context.text)
        assertEquals(budget, countTokensWithJTokKit(context.text))
    }

    @Test
    fun budgetsRenderedPromptAndKeepsShortEvidence() {
        val builder = PromptBuilder(templateStyle = "detailed")
        val question = "What causes flooding?"
        val path = listOf("rainfall", "flooding")
        val budget = countTokensWithJTokKit(builder.buildPrompt(question, listOf(first), listOf(path)))
        val oversized = "unrelated material ".repeat(budget)
        val result = builder.buildBudgetedPrompt(question, listOf(oversized, first), listOf(path), budget, summarize = false)
        assertEquals(listOf(first), result.passages)
        assertEquals(listOf(path), result.paths)
        assertTrue(countTokensWithJTokKit(result.text) <= budget)
    }

    private fun writeConfigOverride(
        source: Path,
        target: Path,
        key: String,
        value: String,
    ) {
        val config = Json.parseToJsonElement(Files.readString(source)).jsonObject
        Files.writeString(target, JsonObject(config + (key to JsonPrimitive(value))).toString())
    }

    private fun fixture(test: (String, BaseConfig, BaseEmbeddingModel) -> Unit) {
        val root = Files.createTempDirectory("causalhippo-integrity")
        mockkStatic(::getLlm, ::getEmbeddingModel)
        mockkConstructor(LLMInterface::class)
        try {
            val config = root.resolve("config.json")
            Files.writeString(config, """{"modelName":"test","embeddingModel":"test","llmApiKey":"","embeddingApiKey":""}""")
            every { anyConstructed<LLMInterface>().generate(any(), any(), any(), any(), any(), any()) } returns "[]"
            val hash = causalrag.utils.SimpleHashEmbedding(32)
            val encoder = mockk<BaseEmbeddingModel>()
            every { encoder.batchEncode(any(), any(), any()) } answers {
                firstArg<List<String>>().map(hash::encode).toTypedArray()
            }
            every { getEmbeddingModel() } returns mockk { every { create(any(), any()) } returns encoder }
            every { getLlm(any()) } returns
                mockk {
                    every { infer(any()) } returns LlmResult("""{"named_entities":[],"triples":[]}""", emptyMap())
                }
            test(config.toString(), BaseConfig(saveDir = root.resolve("hippo").toString()), encoder)
        } finally {
            unmockkConstructor(LLMInterface::class)
            unmockkStatic(::getLlm, ::getEmbeddingModel)
            root.toFile().deleteRecursively()
        }
    }
}
