package hipporag

import hipporag.config.BaseConfig
import hipporag.embeddingmodel.BaseEmbeddingModel
import hipporag.embeddingmodel.EmbeddingModelFactory
import hipporag.embeddingmodel.getEmbeddingModel
import hipporag.embeddingstore.EmbeddingStore
import hipporag.graph.SimpleGraph
import hipporag.llm.BaseLLM
import hipporag.llm.getLlm
import hipporag.utils.LlmResult
import hipporag.utils.retrieveKnn
import io.mockk.every
import io.mockk.mockk
import io.mockk.mockkStatic
import io.mockk.unmockkStatic
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import shared.rag.unified.HippoRagUnifiedAdapter
import shared.rag.unified.UnifiedMode
import shared.rag.unified.UnifiedQuery
import java.nio.file.Files
import java.nio.file.Path
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFails
import kotlin.test.assertTrue

class IndexIntegrityTest {
    private val first = "Alpha connects to Beta."
    private val second = "Alpha connects to Gamma."

    @Test
    fun missingPopulatedGraphFailsBeforeRetrievalCanOverwriteIt() =
        withRag { config, _ ->
            HippoRAG(config).upsert(first)
            val graph = Path.of(config.saveDir, "test_test/graph.json")
            Files.delete(graph)
            assertFails { HippoRAG(config) }
            assertTrue(Files.notExists(graph))
        }

    @Test
    fun snapshotRejectsAnotherIndexesExtractionFileOnSaveAndRestore() =
        withRag { config, _ ->
            val original = HippoRAG(config)
            original.upsert(first)
            val snap = Path.of(config.saveDir, "backup")
            original.saveGraph(snap.toString())
            HippoRAG(config.copy(embeddingModelName = "other")).upsert(second)
            assertFails { original.saveGraph(snap.toString()) }
            val destination = config.copy(saveDir = Path.of(config.saveDir, "restored").toString())
            val restored = HippoRAG(destination)
            restored.loadGraph(snap.toString())
            val name = "openie_results_ner_test.json"
            Files.writeString(snap.resolve(name), Files.readString(Path.of(config.saveDir, name)))
            assertFails { restored.loadGraph(snap.toString()) }
            HippoRagEngine(destination).delete(listOf(first))
        }

    @Test
    fun restoreChecksTheEffectiveOllamaModelEvenForEqualDimensions() =
        withRag { config, _ ->
            val source = config.copy(embeddingProvider = "ollama", ollamaEmbeddingModelName = "model-a")
            val rag = HippoRAG(source)
            rag.upsert(first)
            val snap = Path.of(config.saveDir, "backup")
            rag.saveGraph(snap.toString())
            val dest = source.copy(saveDir = Path.of(config.saveDir, "restored").toString(), ollamaEmbeddingModelName = "model-b")
            assertFails { HippoRAG(dest).loadGraph(snap.toString()) }
            val matching = dest.copy(ollamaEmbeddingModelName = "model-a")
            assertFails { HippoRAG(matching.copy(embeddingProvider = "openai", embeddingModelName = "model-a")).loadGraph(snap.toString()) }
            HippoRAG(matching).loadGraph(snap.toString())
            val metadata = snap.resolve("snapshot.json")
            val fields = Json.parseToJsonElement(Files.readString(metadata)) as JsonObject
            val legacy = fields - "embeddingProvider" + ("embeddingModelName" to JsonPrimitive(source.embeddingModelName))
            Files.writeString(metadata, JsonObject(legacy).toString())
            HippoRAG(matching).loadGraph(snap.toString())
        }

    @Test
    fun invalidQueryVectorDoesNotPoisonTheBatchCache() =
        withRag { config, embedding ->
            val rag = HippoRagEngine(config)
            rag.index(listOf(first))
            val questions = listOf("one", "two")
            val batch = every { embedding.batchEncode(questions, any(), any()) }
            batch returns arrayOf(doubleArrayOf(1.0, 0.0), doubleArrayOf(Double.NaN, 0.0))
            assertFails { rag.retrieveDpr(questions) }
            every { embedding.batchEncode(questions, any(), any()) } returns vectors(questions)
            assertEquals(questions, rag.retrieveDpr(questions).first.map { it.question })
        }

    @Test
    fun graphRerankingAndQaReceiveTheOriginalQuestionForEachBatchEntry() =
        withRag { config, _ ->
            val rag = HippoRagEngine(config)
            rag.index(listOf(first))
            val question = "  誰が\n{fact_before_filter} を作った？  "
            val questions = listOf(question, "Another?", question)
            val prompts = mutableListOf<String>()
            val llm = getLlm(config)
            every { llm.infer(any()) } answers {
                val prompt = firstArg<List<hipporag.utils.Message>>().last().content
                prompts.add(prompt)
                LlmResult(
                    if ("fact_before_filter" in prompt &&
                        !prompt.endsWith("Thought: ")
                    ) {
                        """{"fact":[]}"""
                    } else {
                        "Answer: ok"
                    },
                    emptyMap(),
                )
            }
            val result = rag.ragQa(questions)
            assertEquals(questions, result.solutions.map { it.question })
            assertEquals(questions.size * 2, prompts.size)
            questions.forEachIndexed { index, original ->
                assertTrue(original in prompts[index])
                assertTrue(prompts[questions.size + index].endsWith("Question: $original\nThought: "))
            }
        }

    @Test
    fun restorePreservesGraphAndDenseScoresAcrossRestart() =
        withRag { config, _ ->
            val original = HippoRAG(config)
            original.upsert(listOf(first, second))
            val snapshot = Path.of(config.saveDir, "ranked")
            val llm = getLlm(config)
            every { llm.infer(match { "fact_before_filter" in it.last().content }) } returns
                LlmResult("""{"fact":[["alpha","connects","beta"]]}""", emptyMap())
            val queries = listOf("graph", "dpr").map { QueryParam(it, includeAnswer = false) }
            val results = queries.map { original.query("query", it) }
            assertTrue(!results.first().docScores!!.contentEquals(results.last().docScores!!))
            original.saveGraph(snapshot.toString())
            val destination = config.copy(saveDir = Path.of(config.saveDir, "restored").toString())
            HippoRAG(destination).loadGraph(snapshot.toString())
            val restarted = HippoRAG(destination)
            assertEquals(original.inspectGraph(), restarted.inspectGraph())
            for ((query, expected) in queries.zip(results)) {
                val actual = restarted.query("query", query)
                assertEquals(expected.docs, actual.docs)
                assertEquals(expected.docScores!!.toList(), actual.docScores!!.toList())
            }
        }

    @Test
    fun freshAndOfflineOnlyIndexesCanBeCheckpointed() =
        withRag { config, _ ->
            val source = HippoRagEngine(config)
            val snapshot = Path.of(config.saveDir, "snapshot")
            HippoRAG(source).saveGraph(snapshot.toString())
            val targetConfig = config.copy(saveDir = Path.of(config.saveDir, "target").toString(), llmName = "other")
            val target = HippoRAG(targetConfig)
            target.upsert(second)
            target.loadGraph(snapshot.toString())
            assertTrue(target.query("query", QueryParam("dpr", includeAnswer = false)).docs.isEmpty())

            source.preOpenie(listOf(first))
            HippoRagEngine(config).preOpenie(listOf(second))
            HippoRAG(config).saveGraph(snapshot.toString())
            target.loadGraph(snapshot.toString())
            val provenance = Path.of(targetConfig.saveDir, "openie_results_ner_other.json")
            val docs = (Json.parseToJsonElement(Files.readString(provenance)) as JsonObject).getValue("docs") as JsonArray
            assertEquals(listOf(first, second).map(::JsonPrimitive), docs.map { (it as JsonObject).getValue("passage") })
            Files.delete(snapshot.resolve("snapshot.json"))
            target.drop()
            target.loadGraph(snapshot.toString())
            assertEquals(Files.readString(snapshot.resolve("openie_results_ner_test.json")), Files.readString(provenance))
            target.upsert(listOf(first, second))
            assertEquals(2, target.query("query", QueryParam("dpr", includeAnswer = false)).docs.size)
        }

    @Test
    fun incompatibleModelAndMissingDeclaredProvenancePreserveTarget() =
        withRag { config, _ ->
            val source = HippoRAG(config)
            source.upsert(first)
            val snapshot = Path.of(config.saveDir, "snapshot")
            source.saveGraph(snapshot.toString())
            val target = HippoRAG(config.copy(embeddingModelName = "other"))
            target.upsert(second)
            assertTrue(assertFails { target.loadGraph(snapshot.toString()) }.message.orEmpty().contains("embedding model"))
            assertEquals(listOf(second), target.query("query", QueryParam("dpr", includeAnswer = false)).docs)

            Files.delete(snapshot.resolve("openie_results_ner_test.json"))
            assertFails { source.loadGraph(snapshot.toString()) }
            assertEquals(listOf(first), source.query("query", QueryParam("dpr", includeAnswer = false)).docs)
        }

    @Test
    fun restartRejectsUnreadableOrMislabeledVectorsWithoutOverwritingThem() =
        withRag { config, _ ->
            HippoRAG(config).upsert(first)
            val file = Path.of(config.saveDir, "test_test/chunk_embeddings/vdb_chunk.json")
            val original = Files.readString(file)
            val data = Json.parseToJsonElement(original) as JsonObject
            val wrongText = JsonObject(data + ("texts" to JsonArray(listOf(JsonPrimitive(second))))).toString()
            for (invalid in listOf("{", wrongText)) {
                Files.writeString(file, invalid)
                assertFails { HippoRAG(config) }
                assertEquals(invalid, Files.readString(file))
            }
            Files.delete(file)
            assertFails { HippoRAG(config) }
            Files.writeString(file, original)
            assertEquals(listOf(first), HippoRAG(config).query("query", QueryParam("dpr", includeAnswer = false)).docs)
        }

    @Test
    fun rejectsOverlappingSnapshotAndPreservesIndex() =
        withRag { config, _ ->
            val rag = HippoRAG(config)
            rag.upsert(first)
            val working = Path.of(config.saveDir, "${config.llmName}_${config.embeddingModelName}")
            assertFails { rag.saveGraph(working.toString()) }
            assertTrue(Files.isRegularFile(working.resolve("graph.json")))
            assertFails { rag.loadGraph(working.toString()) }
            assertEquals(listOf(first), HippoRAG(config).query("query", QueryParam("dpr", includeAnswer = false)).docs)
        }

    @Test
    fun rejectsIncompleteSnapshotAndPreservesIndex() =
        withRag { config, _ ->
            val rag = HippoRAG(config)
            rag.upsert(first)
            val snapshot = Files.createDirectories(Path.of(config.saveDir, "invalid", "working_dir")).parent
            assertFails { rag.loadGraph(snapshot.toString()) }
            assertEquals(listOf(first), HippoRAG(config).query("query", QueryParam("dpr", includeAnswer = false)).docs)
        }

    @Test
    fun restoresValidSnapshotAndRejectsCorruptEmbeddings() =
        withRag { config, _ ->
            val rag = HippoRAG(config)
            rag.upsert(first)
            val snapshot = Path.of(config.saveDir, "snapshot")
            rag.saveGraph(snapshot.toString())
            rag.upsert(second)
            rag.loadGraph(snapshot.toString())
            val query = QueryParam("dpr", includeAnswer = false)
            assertEquals(listOf(first), rag.query("query", query).docs)

            Files.writeString(snapshot.resolve("working_dir/chunk_embeddings/vdb_chunk.json"), "invalid")
            assertFails { rag.loadGraph(snapshot.toString()) }
            assertEquals(listOf(first), HippoRAG(config).query("query", query).docs)
        }

    @Test
    fun preservesUnsavedProvenanceInCheckpoint() =
        withRag { base, _ ->
            val config = base.copy(saveOpenie = false)
            val original = HippoRagEngine(config)
            original.index(listOf(first, second))
            val snapshot = Path.of(config.saveDir, "provenance")
            HippoRAG(original).saveGraph(snapshot.toString())
            HippoRAG(config).loadGraph(snapshot.toString())
            val restored = HippoRagEngine(config)
            restored.delete(listOf(first))
            assertEquals(listOf(second), HippoRAG(restored).query("query", QueryParam("dpr", includeAnswer = false)).docs)
        }

    @Test
    fun incompatibleRestorePreservesLiveIndex() =
        withRag { config, encoder ->
            val original = HippoRAG(config)
            original.upsert(first)
            val snapshot = Path.of(config.saveDir, "dimensions")
            original.saveGraph(snapshot.toString())
            every { encoder.batchEncode(any(), any(), any()) } answers {
                Array(firstArg<List<String>>().size) { doubleArrayOf(1.0, 0.0, 0.0) }
            }
            val live = HippoRAG(config.copy(saveDir = Path.of(config.saveDir, "other").toString()))
            live.upsert(second)
            assertFails { live.loadGraph(snapshot.toString()) }
            assertEquals(listOf(second), live.query("query", QueryParam("dpr", includeAnswer = false)).docs)
        }

    @Test
    fun initializationFailureAfterSnapshotPublicationRestoresLiveFiles() =
        withRag { config, encoder ->
            val rag = HippoRAG(config)
            rag.upsert(first)
            val snapshot = Path.of(config.saveDir, "rollback")
            rag.saveGraph(snapshot.toString())
            rag.upsert(second)
            val before = rag.inspectGraph()
            val originalFactory = getEmbeddingModel()
            val failingFactory = mockk<EmbeddingModelFactory>()
            every { failingFactory.create(any(), any()) } throws IllegalStateException("injected initialization failure")
            every { getEmbeddingModel() } returns failingFactory

            val failure = assertFails { rag.loadGraph(snapshot.toString()) }
            assertEquals("injected initialization failure", failure.message)
            assertEquals(before, rag.inspectGraph())
            assertEquals(setOf(first, second), rag.query("query", QueryParam("dpr", includeAnswer = false)).docs.toSet())

            every { originalFactory.create(any(), any()) } returns encoder
            every { getEmbeddingModel() } returns originalFactory
            assertEquals(before, HippoRAG(config).inspectGraph())
            rag.loadGraph(snapshot.toString())
            assertEquals(listOf(first), rag.query("query", QueryParam("dpr", includeAnswer = false)).docs)
        }

    @Test
    fun failedSnapshotRollbackPreservesOtherArtifactsAndReportsTheMissingBackup() =
        withRag { config, _ ->
            val rag = HippoRAG(config)
            rag.upsert(first)
            val root = Path.of(config.saveDir)
            val snapshot = root.resolve("snapshot")
            rag.saveGraph(snapshot.toString())
            rag.upsert(second)
            val before = rag.inspectGraph()
            val originalFactory = getEmbeddingModel()
            val failingFactory = mockk<EmbeddingModelFactory>()
            val displacedBackup = root.resolve("original-provenance.json")
            every { failingFactory.create(any(), any()) } answers {
                val staging =
                    Files.list(root).use { files ->
                        files.filter { it.fileName.toString().startsWith(".hipporag-snapshot-") }.findFirst().orElseThrow()
                    }
                Files.move(staging.resolve("previous-1"), displacedBackup)
                error("injected initialization failure")
            }
            every { getEmbeddingModel() } returns failingFactory
            val failure = assertFails { rag.loadGraph(snapshot.toString()) }
            assertEquals("injected initialization failure", failure.message)
            assertEquals(1, failure.suppressed.size)
            assertEquals(before, rag.inspectGraph())
            assertEquals(setOf(first, second), rag.query("query", QueryParam("dpr", includeAnswer = false)).docs.toSet())

            Files.move(displacedBackup, root.resolve("openie_results_ner_${config.llmName}.json"))
            every { getEmbeddingModel() } returns originalFactory
            assertEquals(before, HippoRAG(config).inspectGraph())
        }

    @Test
    fun emptyUpsertKeepsAnEmptySnapshotRestorable() =
        withRag { config, _ ->
            val index = HippoRagEngine(config)
            val rag = HippoRAG(index)
            rag.upsert(first)
            index.delete(listOf(first))
            rag.upsert(listOf("", "   "))
            val snapshot = Path.of(config.saveDir, "empty-snapshot")
            rag.saveGraph(snapshot.toString())
            rag.upsert(first)
            rag.loadGraph(snapshot.toString())
            assertTrue(rag.query("query", QueryParam("dpr", includeAnswer = false)).docs.isEmpty())
            assertTrue((rag.inspectGraph()["nodes"] as List<*>).isEmpty())
            assertFails { rag.query("query", QueryParam("unsupported", includeAnswer = true)) }
        }

    @Test
    fun restartCheckpointCopiesPersistedProvenanceAndOfflineRestoreUsesIt() =
        withRag { config, _ ->
            HippoRAG(config).upsert(first)
            val restarted = HippoRAG(config)
            val before = restarted.inspectGraph()
            val snapshot = Path.of(config.saveDir, "restart-snapshot")
            restarted.saveGraph(snapshot.toString())
            val provenance = Path.of(config.saveDir, "openie_results_ner_${config.llmName}.json")
            assertEquals(Files.readString(provenance), Files.readString(snapshot.resolve(provenance.fileName)))

            val offline = HippoRAG(config.copy(saveDir = Path.of(config.saveDir, "offline").toString(), openieMode = "offline"))
            offline.loadGraph(snapshot.toString())
            assertEquals(before, offline.inspectGraph())
        }

    @Test
    fun deletingUnknownThenLastDocumentKeepsStoresConsistent() =
        withRag { config, _ ->
            val rag = HippoRagEngine(config)
            rag.index(listOf(first))
            rag.delete(listOf("missing document"))
            assertEquals(listOf(first), HippoRAG(rag).query("query", QueryParam("dpr", includeAnswer = false)).docs)

            rag.delete(listOf(first))
            val openie = Path.of(config.saveDir, "openie_results_ner_${config.llmName}.json")
            assertTrue(Files.notExists(openie))
            assertTrue(HippoRAG(config).query("query", QueryParam("dpr", includeAnswer = false)).docs.isEmpty())
        }

    @Test
    fun rejectsMismatchedEmbeddingStoresBeforePublishing() =
        withRag { config, _ ->
            val rag = HippoRAG(config)
            rag.upsert(first)
            val snapshot = Path.of(config.saveDir, "mixed-dimensions")
            rag.saveGraph(snapshot.toString())
            val file = snapshot.resolve("working_dir/entity_embeddings/vdb_entity.json")
            val data = Json.parseToJsonElement(Files.readString(file)) as JsonObject
            val rows = data.getValue("embeddings") as JsonArray
            val mismatched =
                JsonObject(data + ("embeddings" to JsonArray(rows.map { vector -> JsonArray((vector as JsonArray).take(1)) })))
            Files.writeString(file, mismatched.toString())
            val error = assertFails { rag.loadGraph(snapshot.toString()) }
            assertTrue(error.message.orEmpty().contains("inconsistent embedding dimensions"))
            assertEquals(listOf(first), rag.query("query", QueryParam("dpr", includeAnswer = false)).docs)
        }

    @Test
    fun rejectsInvalidSnapshotPathsAndStillAcceptsALegacyWorkingDirectory() =
        withRag { config, _ ->
            val rag = HippoRAG(config)
            rag.upsert(first)
            val snapshot = Path.of(config.saveDir, "legacy-source")
            rag.saveGraph(snapshot.toString())
            for (path in listOf("", config.saveDir, snapshot.resolve("missing").toString())) {
                assertFails { rag.loadGraph(path) }
            }
            assertFails { rag.saveGraph("") }
            assertFails { rag.saveGraph(config.saveDir) }
            rag.upsert(second)
            rag.loadGraph(snapshot.resolve("working_dir").toString())

            assertEquals(listOf(first), rag.query("query", QueryParam("dpr", includeAnswer = false)).docs)
            assertTrue(Files.notExists(Path.of(config.saveDir, "openie_results_ner_${config.llmName}.json")))
        }

    @Test
    fun rejectsMisalignedAndInvalidEmbeddingRowsWithoutReplacingIndex() =
        withRag { config, _ ->
            val rag = HippoRAG(config)
            rag.upsert(listOf(first, second))
            val snapshot = Path.of(config.saveDir, "invalid-embeddings")
            rag.saveGraph(snapshot.toString())
            val file = snapshot.resolve("working_dir/chunk_embeddings/vdb_chunk.json")
            val store = Json.parseToJsonElement(Files.readString(file)) as JsonObject
            val ids = store.getValue("hashIds") as JsonArray
            val rows = store.getValue("embeddings") as JsonArray
            val invalid =
                listOf(
                    ("texts" to JsonArray(emptyList())) to "Misaligned embedding store",
                    ("embeddings" to JsonArray(emptyList())) to "Misaligned embedding store",
                    ("hashIds" to JsonArray(List(ids.size) { ids.first() })) to "Invalid embedding store",
                    ("embeddings" to JsonArray(listOf(JsonArray(emptyList())) + rows.drop(1))) to "Invalid embedding store",
                    ("embeddings" to JsonArray(rows.take(1) + listOf(JsonArray(listOf(JsonPrimitive(1.0)))))) to "Invalid embedding store",
                )
            val before = rag.inspectGraph()
            for ((field, expected) in invalid) {
                Files.writeString(file, JsonObject(store + field).toString())
                val error = assertFails { rag.loadGraph(snapshot.toString()) }
                assertTrue(error.message.orEmpty().contains(expected), error.message)
                assertEquals(before, rag.inspectGraph())
            }
            assertEquals(setOf(first, second), rag.query("query", QueryParam("dpr", includeAnswer = false)).docs.toSet())
        }

    @Test
    fun rejectsSnapshotWhenGraphLosesItsFactStore() =
        withRag { config, _ ->
            val rag = HippoRAG(config)
            rag.upsert(first)
            val snapshot = Path.of(config.saveDir, "missing-facts")
            rag.saveGraph(snapshot.toString())
            Files.delete(snapshot.resolve("working_dir/fact_embeddings/vdb_fact.json"))
            val error = assertFails { rag.loadGraph(snapshot.toString()) }
            assertTrue(error.message.orEmpty().contains("graph and embedding stores are inconsistent"))
            assertEquals(listOf(first), rag.query("query", QueryParam("dpr", includeAnswer = false)).docs)
        }

    @Test
    fun forcingOpenieRebuildPreservesTheCommittedPassages() =
        withRag { config, _ ->
            HippoRagEngine(config).index(listOf(first))
            val restarted = HippoRagEngine(config.copy(forceOpenieFromScratch = true))
            restarted.index(listOf(second))
            val before = HippoRAG(restarted).query("query", QueryParam("dpr", includeAnswer = false)).docs
            assertEquals(setOf(first, second), before.toSet())
            restarted.delete(listOf(first))
            assertEquals(listOf(second), HippoRAG(restarted).query("query", QueryParam("dpr", includeAnswer = false)).docs)
        }

    @Test
    fun rejectsGraphSnapshotsWithUnnamedVerticesOrDanglingEdges() =
        withRag { config, _ ->
            val rag = HippoRAG(config)
            rag.upsert(first)
            val snapshot = Path.of(config.saveDir, "invalid-graph")
            rag.saveGraph(snapshot.toString())
            val file = snapshot.resolve("working_dir/graph.json")
            val graph = Json.parseToJsonElement(Files.readString(file)) as JsonObject
            val vertices = graph.getValue("vertices") as JsonArray
            val edges = graph.getValue("edges") as JsonArray
            val unnamed = JsonArray(listOf(JsonObject(emptyMap())) + vertices.drop(1))
            val dangling = JsonArray(listOf(JsonObject((edges.first() as JsonObject) + ("target" to JsonPrimitive(999)))) + edges.drop(1))

            Files.writeString(file, JsonObject(graph + ("vertices" to unnamed)).toString())
            assertTrue(assertFails { rag.loadGraph(snapshot.toString()) }.message.orEmpty().contains("unnamed vertices"))
            Files.writeString(file, JsonObject(graph + ("edges" to dangling)).toString())
            assertTrue(assertFails { rag.loadGraph(snapshot.toString()) }.message.orEmpty().contains("invalid edges"))
            assertEquals(listOf(first), rag.query("query", QueryParam("dpr", includeAnswer = false)).docs)
        }

    @Test
    fun deletingWithoutProvenancePreservesCommittedEvidence() =
        withRag { config, _ ->
            HippoRagEngine(config).index(listOf(first, second))
            Files.delete(Path.of(config.saveDir, "openie_results_ner_${config.llmName}.json"))
            val restarted = HippoRagEngine(config)
            val rag = HippoRAG(restarted)
            val before = rag.inspectGraph()
            val error = assertFails { restarted.delete(listOf(first)) }
            assertTrue(error.message.orEmpty().contains("without OpenIE provenance"))
            assertEquals(before, rag.inspectGraph())
            assertEquals(setOf(first, second), rag.query("query", QueryParam("dpr", includeAnswer = false)).docs.toSet())
        }

    @Test
    fun dropClearsPersistentIndexAndAllowsRebuilding() =
        withRag { config, _ ->
            val rag = HippoRAG(config)
            rag.upsert(first)
            assertTrue(assertFails { rag.query("query", QueryParam("unsupported")) }.message.orEmpty().contains("Unsupported"))
            rag.drop()
            assertTrue(rag.query("query", QueryParam("dpr", includeAnswer = false)).docs.isEmpty())
            assertTrue(Files.notExists(Path.of(config.saveDir, "openie_results_ner_${config.llmName}.json")))
            rag.upsert(second)
            val result = rag.query("query", QueryParam("hippo", includeAnswer = true))
            assertEquals(listOf(second), result.answerContext)
            assertEquals("Alpha", result.answer)
        }

    @Test
    fun metadataOnlyAsyncQueryDoesNotRequireAnIndex() =
        withRag { config, _ ->
            val adapter = HippoRagUnifiedAdapter(HippoRAG(config))
            val response =
                runBlocking {
                    adapter.aquery(
                        "query",
                        UnifiedQuery(mode = UnifiedMode.DPR, includeAnswer = false, includeContext = false, includeReferences = false),
                    )
                }
            assertTrue(response.context.isEmpty())
            assertTrue(response.references.isEmpty())
            assertEquals("dpr", response.metadata["modeUsed"])
        }

    @Test
    fun retainsSharedEntityWhenDeletingAfterRestart() =
        withRag { config, _ ->
            HippoRagEngine(config).index(listOf(first, second))
            val restarted = HippoRagEngine(config)
            restarted.delete(listOf(first))
            val graph = HippoRAG(restarted).inspectGraph()
            val nodes = graph["nodes"] as List<*>
            assertTrue(nodes.any { (it as Map<*, *>)["content"] == "alpha" })
            assertEquals(3, nodes.size)
        }

    @Test
    fun embeddingFailureKeepsCommittedIndexAndCanBeRetried() =
        withRag { config, embedding ->
            val rag = HippoRAG(config)
            rag.upsert(first)
            every { embedding.batchEncode(match { it.any { text -> text.startsWith("('") } }, any(), any()) } throws
                IllegalStateException("fact encoder down")
            assertFails { rag.upsert(second) }
            assertEquals(listOf(first), rag.query("query", QueryParam("dpr", includeAnswer = false)).docs)
            assertEquals(listOf(first), HippoRAG(config).query("query", QueryParam("dpr", includeAnswer = false)).docs)
            every { embedding.batchEncode(any(), any(), any()) } answers { vectors(firstArg()) }
            rag.upsert(second)
            assertEquals(setOf(first, second), rag.query("query", QueryParam("dpr", includeAnswer = false)).docs.toSet())
            assertEquals(5, (rag.inspectGraph()["nodes"] as List<*>).size)
        }

    @Test
    fun preservesGraphBackupWhenAnIndexRollbackCannotReplaceTheLiveFile() =
        withRag { config, embedding ->
            val rag = HippoRAG(config)
            rag.upsert(first)
            val root = Path.of(config.saveDir)
            val graph = root.resolve("test_test/graph.json")
            val original = Files.readString(graph)
            every { embedding.batchEncode(match { it.any { text -> text.startsWith("('") } }, any(), any()) } answers {
                Files.delete(graph)
                Files.createDirectory(graph)
                Files.writeString(graph.resolve("blocking-file"), "simulated storage error")
                error("fact encoder down")
            }

            val failure = assertFails { rag.upsert(second) }
            assertEquals("fact encoder down", failure.message)
            assertEquals(1, failure.suppressed.size)
            val backup =
                Files.list(root).use { files ->
                    files.filter { it.fileName.toString().startsWith(".index-backup-") }.findFirst().orElseThrow()
                }
            val graphBackup = backup.resolve("3")
            assertEquals(original, Files.readString(graphBackup))
            assertEquals(listOf(first), rag.query("query", QueryParam("dpr", includeAnswer = false)).docs)

            graph.toFile().deleteRecursively()
            Files.move(graphBackup, graph)
            assertEquals(listOf(first), HippoRAG(config).query("query", QueryParam("dpr", includeAnswer = false)).docs)
        }

    @Test
    fun synonymNeighborsAreSortedByCosineIncludingZeroVectors() {
        val (ids, scores) =
            retrieveKnn(
                listOf("query"),
                listOf("weak", "opposite", "zero", "strong"),
                arrayOf(doubleArrayOf(2.0, 0.0)),
                arrayOf(doubleArrayOf(3.0, 4.0), doubleArrayOf(-1.0, 0.0), doubleArrayOf(0.0, 0.0), doubleArrayOf(7.0, 0.0)),
                3,
            ).getValue("query")
        assertEquals(listOf("strong", "weak", "zero"), ids)
        assertEquals(listOf(1.0, 0.6, 0.0), scores)
    }

    @Test
    fun incrementalAndDeletedGraphMatchFreshBuilds() =
        withRag { config, _ ->
            val rag = HippoRagEngine(config)
            rag.index(listOf(first))
            val firstGraph = HippoRAG(rag).inspectGraph()
            rag.index(listOf(second))
            val batch = HippoRagEngine(config.copy(saveDir = Path.of(config.saveDir, "batch").toString()))
            batch.index(listOf(first, second))
            assertEquals(HippoRAG(batch).inspectGraph()["edges"], HippoRAG(rag).inspectGraph()["edges"])
            rag.delete(listOf(second))
            assertEquals(firstGraph["edges"], HippoRAG(rag).inspectGraph()["edges"])
        }

    @Test
    fun passageReceivesRankFromRecognizedEntityEvenInDirectedStorage() =
        withRag { config, _ ->
            val rag = HippoRagEngine(config.copy(isDirectedGraph = true, passageNodeWeight = 0.0))
            rag.index(listOf(first))
            val llm = getLlm(config)
            every { llm.infer(any()) } returns LlmResult("""{"fact":[["alpha","connects","beta"]]}""", emptyMap())
            val result = rag.retrieve(listOf("query")).first.single()
            val score = result.docScores!!.single()
            assertTrue(score > 0.0 && score < 1.0)
        }

    @Test
    fun denseAndFactRetrievalHonorNormalizationOnReopenedEmbeddings() =
        withRag { config, embedding ->
            val calls = mutableListOf<Pair<String, List<String>>>()
            every { embedding.batchEncode(any(), any(), any()) } answers {
                val texts = firstArg<List<String>>()
                val instruction = secondArg<String?>()
                if (instruction != null) calls.add(instruction to texts)
                texts
                    .map {
                        when {
                            it == first || "beta')" in it -> doubleArrayOf(8.0, 6.0)
                            else -> doubleArrayOf(1.0, 0.0)
                        }
                    }.toTypedArray()
            }
            config.linkingTopK = 1
            val writer = HippoRagEngine(config)
            writer.index(listOf(first, second))
            val rag = HippoRagEngine(config)
            val (dense, _) = rag.retrieveDpr(listOf("query", "query"), numToRetrieve = 1)
            assertTrue(dense.all { it.docs == listOf(second) })
            assertEquals(listOf("query"), calls.single().second)
            assertTrue("documents" in calls.single().first)
            val llm = getLlm(config)
            var prompt = ""
            every { llm.infer(any()) } answers {
                prompt = firstArg<List<hipporag.utils.Message>>().last().content
                LlmResult("""{"fact":[]}""", emptyMap())
            }
            rag.retrieve(listOf("query"))
            assertTrue("gamma" in prompt && "beta" !in prompt, prompt)
            assertEquals(2, calls.size)
            config.embeddingReturnAsNormalized = false
            assertEquals(
                listOf(first),
                HippoRagEngine(config)
                    .retrieveDpr(listOf("query"), numToRetrieve = 1)
                    .first
                    .single()
                    .docs,
            )
        }

    @Test
    fun denseTiesUseReverseIndexOrderAndKeepScoresAligned() =
        withRag { config, _ ->
            val rag = HippoRagEngine(config)
            rag.index(listOf(first, second))
            val result = rag.retrieveDpr(listOf("tied query")).first.single()
            assertEquals(listOf(second, first), result.docs)
            assertEquals(listOf(1.0, 1.0), result.docScores!!.toList())
        }

    @Test
    fun highDampingPageRankMatchesTheTwoNodeStationaryDistribution() {
        val graph = SimpleGraph(directed = false)
        graph.addVertices(mapOf("name" to listOf("A", "B")))
        graph.addEdges(listOf("A" to "B"), listOf(1.0))
        val scores = graph.personalizedPageRank(doubleArrayOf(1.0, 0.0), damping = 0.99)
        assertEquals(1.0 / 1.99, scores[0], 1e-9)
        assertEquals(0.99 / 1.99, scores[1], 1e-9)
    }

    @Test
    fun rejectedFactsUseDensePassageScores() =
        withRag { config, _ ->
            val rag = HippoRagEngine(config)
            rag.index(listOf(first, second))
            val dense = rag.retrieveDpr(listOf("query")).first.single()
            val graph = rag.retrieve(listOf("query")).first.single()
            assertEquals(dense.docs, graph.docs)
            assertTrue(dense.docScores!!.contentEquals(graph.docScores!!))
        }

    @Test
    fun sharedFactConnectsBothPassagesWhenItsWeightAccumulates() =
        withRag { config, embedding ->
            every { embedding.batchEncode(any(), any(), any()) } answers {
                firstArg<List<String>>()
                    .map { text ->
                        if (text == "beta") doubleArrayOf(0.0, 1.0) else doubleArrayOf(1.0, 0.0)
                    }.toTypedArray()
            }
            val paraphrase = "Alpha connects to Beta in another report."
            val rag = HippoRAG(config)
            rag.upsert(listOf(first, paraphrase))
            assertEquals(setOf(first, paraphrase), rag.query("query", QueryParam("graph", includeAnswer = false)).docs.toSet())
            val graph = rag.inspectGraph()
            val nodes = graph["nodes"] as List<*>
            val edges = graph["edges"] as List<*>
            val entityIndices =
                nodes.indices.filter { index -> (nodes[index] as Map<*, *>)["content"] in setOf("alpha", "beta") }.toSet()
            assertEquals(2, entityIndices.size)
            assertTrue(
                edges.map { it as Map<*, *> }.any { edge ->
                    edge["source"] in entityIndices && edge["target"] in entityIndices && (edge["weight"] as Number).toDouble() == 2.0
                },
            )
        }

    @Test
    fun reindexingLegacyFactTextReplacesItsEmbeddingWithoutDuplicatingTheGraph() =
        withRag { config, embedding ->
            val rag = HippoRagEngine(config)
            rag.index(listOf(first))
            val graph = HippoRAG(rag).inspectGraph()
            val directory = Path.of(config.saveDir, "test_test", "fact_embeddings").toString()
            val legacy = EmbeddingStore(embedding, directory, "fact")
            legacy.delete(legacy.getAllIds().toSet())
            legacy.insertStrings(listOf("[alpha, connects, beta]"))
            val reopened = HippoRagEngine(config)
            reopened.index(listOf(first))
            assertEquals(setOf("('alpha', 'connects', 'beta')"), EmbeddingStore(embedding, directory, "fact").getAllTexts())
            assertEquals(graph["edges"], HippoRAG(reopened).inspectGraph()["edges"])
        }

    @Test
    fun mixedOpenIeRowsIndexOnlyCompleteFactsAndKeepPassagesWithoutFacts() =
        withRag { config, embedding ->
            val encoded = mutableListOf<String>()
            every { embedding.batchEncode(any(), any(), any()) } answers {
                val texts = firstArg<List<String>>()
                encoded += texts
                vectors(texts)
            }
            val llm = getLlm(config)
            every { llm.infer(any()) } answers {
                val prompt = firstArg<List<hipporag.utils.Message>>().last().content
                when {
                    "<named_entities>" !in prompt -> {
                        LlmResult("""["Alpha","Beta","Unused"]""", emptyMap())
                    }

                    "Gamma" in prompt -> {
                        LlmResult("[]", emptyMap())
                    }

                    else -> {
                        LlmResult(
                            """{"triples":[["Alpha","connects","Beta"],["bad",{}, "row"],["X","","Y","Z"],["!","r","X"]""",
                            mapOf("finish_reason" to "length"),
                        )
                    }
                }
            }
            val rag = HippoRagEngine(config)
            rag.index(listOf(first, second))
            val nodes = HippoRAG(rag).inspectGraph()["nodes"] as List<*>
            assertEquals(setOf("alpha", "beta", first, second), nodes.map { (it as Map<*, *>)["content"] }.toSet())
            assertEquals(listOf("('alpha', 'connects', 'beta')"), encoded.filter { it.startsWith("(") })
            assertEquals(0, rag.lastIndexingReport.failedChunkCount)
        }

    @Test
    fun rebuildsMissingPassageEdgesOnRetry() =
        withRag { config, _ ->
            HippoRagEngine(config).index(listOf(first))
            val graph = Path.of(config.saveDir, "test_test", "graph.json")
            val original = Json.parseToJsonElement(Files.readString(graph)) as JsonObject
            Files.writeString(graph, JsonObject(original + ("edges" to JsonArray(emptyList()))).toString())

            val rag = HippoRagEngine(config)
            rag.index(listOf(first))
            assertTrue((HippoRAG(rag).inspectGraph()["edges"] as List<*>).isNotEmpty())
        }

    @Test
    fun graphAndDprReadersPreserveRankedPassagesAndQuestion() =
        withRag { config, _ ->
            val prompts = mutableListOf<String>()
            val llm = mockk<BaseLLM>()
            every { llm.infer(any()) } answers {
                prompts += firstArg<List<hipporag.utils.Message>>().last().content
                LlmResult("Answer: ok", emptyMap())
            }
            every { getLlm(any()) } returns llm
            val rag = HippoRagEngine(config.copy(qaTopK = 2))
            val docs = listOf(" Two\nBody 2 ", "One\nBody 1", "Unused")
            val question = "Which passage mentions \${prompt_user}?"
            val ranked = listOf(hipporag.utils.QuerySolution(question, docs))
            rag.ragQaWithSolutions(ranked)
            rag.ragQaDprWithSolutions(ranked)
            val expected =
                "Wikipedia Title:  Two\nBody 2 \n\nWikipedia Title: One\nBody 1\n\nQuestion: $question\nThought: "
            assertEquals(listOf(expected, expected), prompts)
        }

    @Test
    fun zeroQaPassagesInUnifiedFactoryRetainsRetrievalResults() =
        withRag { config, _ ->
            val handle =
                shared.rag.unified.UnifiedRagFactory.create(
                    shared.rag.unified.RagId.HIPPO_RAG,
                    overrides = mapOf("saveDir" to config.saveDir, "qaTopK" to 0),
                )
            try {
                handle.rag.upsert(first)
                val query = UnifiedQuery(mode = UnifiedMode.DPR)
                val response = handle.rag.query("query", query)
                assertTrue(response.context.isEmpty())
                assertTrue(response.references.isEmpty())
                assertEquals("Alpha", response.answer)
                assertEquals(
                    first,
                    handle.rag
                        .query("query", query.copy(includeAnswer = false))
                        .context
                        .single()
                        .text,
                )
            } finally {
                handle.close()
            }
        }

    @Test
    fun reportsOnlyPassagesIncludedInAnswerPrompt() =
        withRag { config, _ ->
            val rag = HippoRagEngine(config.copy(qaTopK = 1))
            rag.index(listOf(first, second))
            val adapter = HippoRagUnifiedAdapter(HippoRAG(rag))
            val query = UnifiedQuery(mode = UnifiedMode.DPR, topK = 2)
            val response = adapter.query("query", query)
            assertEquals(1, response.context.size)
            assertEquals(1, response.references.size)
            assertEquals(2, adapter.query("query", query.copy(includeAnswer = false)).context.size)
            val referencesOnly =
                runBlocking { adapter.aquery("query", query.copy(includeAnswer = false, includeContext = false, includeReferences = true)) }
            assertTrue(referencesOnly.context.isEmpty())
            assertEquals(2, referencesOnly.references.size)
        }

    @Test
    fun invalidatesRetrievalAfterIncrementalIndex() =
        withRag { config, _ ->
            val rag = HippoRagEngine(config)
            rag.index(listOf(first))
            rag.retrieveDpr(listOf("query"))
            rag.index(listOf(second))
            assertEquals(
                setOf(first, second),
                rag
                    .retrieveDpr(listOf("query"))
                    .first
                    .single()
                    .docs
                    .toSet(),
            )
        }

    @Test
    fun retriesFailedOpenIeForAnExistingChunk() =
        withRag { config, _ ->
            var fail = true
            every { getLlm(any()) } returns
                object : BaseLLM {
                    override fun infer(messages: List<hipporag.utils.Message>): LlmResult {
                        check(!fail) { "OpenIE temporarily unavailable" }
                        return LlmResult("""{"named_entities":["Alpha","Beta"],"triples":[["Alpha","connects","Beta"]]}""", emptyMap())
                    }
                }
            val rag = HippoRagEngine(config)
            rag.index(listOf(first))
            assertEquals(1, (HippoRAG(rag).inspectGraph()["nodes"] as List<*>).size)
            fail = false
            rag.index(listOf(first))
            assertEquals(3, (HippoRAG(rag).inspectGraph()["nodes"] as List<*>).size)
        }

    private fun vectors(texts: List<String>): Array<DoubleArray> = Array(texts.size) { doubleArrayOf(1.0, 0.0) }

    private fun withRag(test: (BaseConfig, BaseEmbeddingModel) -> Unit) {
        val dir = Files.createTempDirectory("hipporag-integrity")
        mockkStatic(::getEmbeddingModel, ::getLlm)
        try {
            val embedding = mockk<BaseEmbeddingModel>()
            every { embedding.batchEncode(any(), any(), any()) } answers { vectors(firstArg()) }
            every { getEmbeddingModel() } returns mockk { every { create(any(), any()) } returns embedding }
            val llm = mockk<BaseLLM>()
            every { llm.infer(any()) } answers {
                val messages = firstArg<List<hipporag.utils.Message>>()
                val prompt = messages.last().content
                val target = if ("Gamma" in prompt) "Gamma" else "Beta"
                val reply =
                    when {
                        "Question:" in prompt -> "Answer: Alpha"
                        else -> """{"named_entities":["Alpha","$target"],"triples":[["Alpha","connects","$target"]]}"""
                    }
                LlmResult(reply, emptyMap())
            }
            every { getLlm(any()) } returns llm
            test(BaseConfig(saveDir = dir.toString(), llmName = "test", embeddingModelName = "test"), embedding)
        } finally {
            unmockkStatic(::getEmbeddingModel, ::getLlm)
            dir.toFile().deleteRecursively()
        }
    }
}
