package com.youtu.graphrag.server.api

import com.youtu.graphrag.shared.config.ConfigManager
import com.youtu.graphrag.shared.llm.LlmClient
import com.youtu.graphrag.shared.retriever.IrcotPromptSource
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.jsonObject
import tools.jackson.databind.ObjectMapper
import tools.jackson.module.kotlin.jacksonObjectMapper
import java.nio.file.Files
import java.nio.file.Path
import kotlin.io.path.createDirectories
import kotlin.io.path.exists
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNotNull
import kotlin.test.assertTrue

class QuestionAnsweringServiceTest {
    private val mapper = jacksonObjectMapper()

    @Test
    fun `answer question returns triples chunks and qa response fields`() {
        val root = createRootDir()
        val config = createTestConfig(root)

        writeCorpus(
            root = root,
            datasetName = "qa_ds",
            documents =
                listOf(
                    mapOf(
                        "title" to "FC Barcelona",
                        "text" to "Lionel Messi played for FC Barcelona and won many titles.",
                    ),
                ),
        )

        val constructionService = GraphConstructionService(config = config, rootDir = root)
        constructionService.constructGraph("qa_ds")

        val qaService =
            QuestionAnsweringService(
                config = config,
                rootDir = root,
                llmClient = createMockLlmClient(),
            )
        val callbackStages = mutableListOf<String>()
        val response =
            runBlocking {
                qaService.answerQuestion(
                    "qa_ds",
                    "Who played for FC Barcelona?",
                    onQaUpdate = { update -> callbackStages.add(update.stage) },
                )
            }

        assertTrue(response.answer.isNotBlank())
        assertTrue(response.subQuestions.isNotEmpty())
        assertTrue(response.reasoningSteps.isNotEmpty())
        assertTrue(response.retrievedTriples.all { triple -> triple.isNotBlank() })
        assertTrue(response.retrievedChunks.isNotEmpty())
        assertTrue(response.visualizationData["subqueries"] != null)
        assertTrue(response.visualizationData["knowledge_graph"] != null)
        assertTrue(response.visualizationData["reasoning_flow"] != null)
        assertTrue(response.visualizationData["retrieval_details"]?.jsonObject != null)
        assertTrue(response.reasoningSteps.any { it.type == "ircot_step" })
        assertTrue("decompose" in callbackStages)
        assertTrue("sub_question" in callbackStages)
        assertTrue("ircot_start" in callbackStages)
        assertTrue("ircot" in callbackStages)
    }

    @Test
    fun `answer question rejects missing dataset graph even when demo exists`() {
        val root = createRootDir()
        val config = createTestConfig(root)

        root.resolve("data/demo").createDirectories()
        mapper.writerWithDefaultPrettyPrinter().writeValue(
            root.resolve("data/demo/demo_corpus.json").toFile(),
            listOf(
                mapOf(
                    "title" to "Demo Title",
                    "text" to "Demo graph fallback content about a sample entity.",
                ),
            ),
        )

        val constructionService = GraphConstructionService(config = config, rootDir = root)
        constructionService.constructGraph("demo")

        assertTrue(root.resolve("output/graphs/demo_new.json").exists())

        val qaService =
            QuestionAnsweringService(
                config = config,
                rootDir = root,
                llmClient = createMockLlmClient(),
            )
        runBlocking {
            assertFailsWith<GraphArtifactNotFoundException> {
                qaService.answerQuestion("missing_ds", "What does demo mention?")
            }
        }
    }

    @Test
    fun `answer question supports multi-subquestion decomposition and subquestion reasoning steps`() {
        val root = createRootDir()
        val config = createTestConfig(root)

        writeCorpus(
            root = root,
            datasetName = "multi_ds",
            documents =
                listOf(
                    mapOf(
                        "title" to "Project Alpha",
                        "text" to "Alice leads Project Alpha. Project Alpha is based in Tokyo.",
                    ),
                ),
        )

        val constructionService = GraphConstructionService(config = config, rootDir = root)
        constructionService.constructGraph("multi_ds")

        val qaService =
            QuestionAnsweringService(
                config = config,
                rootDir = root,
                llmClient = createMockLlmClient(),
            )
        val updates = mutableListOf<QaStageUpdate>()
        val response =
            runBlocking {
                qaService.answerQuestion(
                    "multi_ds",
                    "Who leads Project Alpha and where is Project Alpha based?",
                    onQaUpdate = { update -> updates.add(update) },
                )
            }

        assertTrue(response.subQuestions.size >= 2)
        val subQuestionSteps = response.reasoningSteps.filter { it.type == "sub_question" }
        assertTrue(subQuestionSteps.size >= 2)
        assertTrue(subQuestionSteps.all { step -> step.question.isNotBlank() })

        val decomposeUpdate = updates.firstOrNull { update -> update.stage == "decompose" }
        assertNotNull(decomposeUpdate)
        assertTrue(decomposeUpdate.payload["parallel_subquestions"] == true)
    }

    @Test
    fun `answer question uses injected llm client output when available`() {
        val root = createRootDir()
        val config = createTestConfig(root)
        config.overrideConfig(
            mapOf(
                "triggers" to mapOf("mode" to "noagent"),
            ),
        )

        writeCorpus(
            root = root,
            datasetName = "llm_ds",
            documents =
                listOf(
                    mapOf(
                        "title" to "Project Alpha",
                        "text" to "Alice leads Project Alpha.",
                    ),
                ),
        )

        val constructionService = GraphConstructionService(config = config, rootDir = root)
        constructionService.constructGraph("llm_ds")

        val qaService =
            QuestionAnsweringService(
                config = config,
                rootDir = root,
                llmClient =
                    object : LlmClient {
                        override fun complete(prompt: String): String = "LLM injected answer"
                    },
            )

        val response =
            runBlocking {
                qaService.answerQuestion(
                    "llm_ds",
                    "Who leads Project Alpha?",
                )
            }

        assertTrue(response.answer == "LLM injected answer")
    }

    @Test
    fun `answer question preserves initial answer when ircot response has no new-query marker`() {
        val root = createRootDir()
        val config = createTestConfig(root)

        writeCorpus(
            root = root,
            datasetName = "ircot_fallback_ds",
            documents =
                listOf(
                    mapOf(
                        "title" to "Project Alpha",
                        "text" to "Alice leads Project Alpha.",
                    ),
                ),
        )

        val constructionService = GraphConstructionService(config = config, rootDir = root)
        constructionService.constructGraph("ircot_fallback_ds")

        var retrievalPromptCalls = 0
        val qaService =
            QuestionAnsweringService(
                config = config,
                rootDir = root,
                llmClient =
                    object : LlmClient {
                        override fun complete(prompt: String): String =
                            when {
                                prompt.contains("decomposition", ignoreCase = true) || prompt.contains("decompose", ignoreCase = true) -> {
                                    """
                                    {
                                      "sub_questions": [{"sub-question": "Who leads Project Alpha?"}],
                                      "involved_types": {"nodes": [], "relations": [], "attributes": []}
                                    }
                                    """.trimIndent()
                                }

                                prompt.contains("ircot", ignoreCase = true) || prompt.contains("Previous Thoughts") -> {
                                    "IRCoT step results. I don't have a new query."
                                }

                                else -> {
                                    retrievalPromptCalls += 1
                                    if (retrievalPromptCalls == 1) {
                                        "Seed answer from initial context."
                                    } else {
                                        ""
                                    }
                                }
                            }
                    },
            )

        val response =
            runBlocking {
                qaService.answerQuestion(
                    "ircot_fallback_ds",
                    "Who leads Project Alpha?",
                )
            }

        assertTrue(response.answer == "Seed answer from initial context.")
        assertTrue(response.reasoningSteps.count { it.type == "ircot_step" } == 1)
    }

    @Test
    fun `answer question extracts multiline final-answer marker before new-query text`() {
        val root = createRootDir()
        val config = createTestConfig(root)

        writeCorpus(
            root = root,
            datasetName = "ircot_marker_ds",
            documents =
                listOf(
                    mapOf(
                        "title" to "Project Alpha",
                        "text" to "Project Alpha is based in Tokyo.",
                    ),
                ),
        )

        val constructionService = GraphConstructionService(config = config, rootDir = root)
        constructionService.constructGraph("ircot_marker_ds")

        var retrievalPromptCalls = 0
        val qaService =
            QuestionAnsweringService(
                config = config,
                rootDir = root,
                llmClient =
                    object : LlmClient {
                        override fun complete(prompt: String): String =
                            when {
                                prompt.contains("decomposition", ignoreCase = true) || prompt.contains("decompose", ignoreCase = true) -> {
                                    """
                                    {
                                      "sub_questions": [{"sub-question": "Where is Project Alpha based?"}],
                                      "involved_types": {"nodes": [], "relations": [], "attributes": []}
                                    }
                                    """.trimIndent()
                                }

                                prompt.contains("Previous Thoughts") -> {
                                    """
                                    Reasoning trace:
                                    So the answer is:
                                    Tokyo
                                    The new query is:
                                    Who leads Project Alpha?
                                    """.trimIndent()
                                }

                                else -> {
                                    retrievalPromptCalls += 1
                                    if (retrievalPromptCalls == 1) {
                                        "Initial fallback answer"
                                    } else {
                                        ""
                                    }
                                }
                            }
                    },
            )

        val response =
            runBlocking {
                qaService.answerQuestion(
                    "ircot_marker_ds",
                    "Where is Project Alpha based?",
                )
            }

        assertEquals("Tokyo", response.answer)
        assertEquals(1, response.reasoningSteps.count { it.type == "ircot_step" })
    }

    @Test
    fun `answer question continues ircot when new-query marker is present and different`() {
        val root = createRootDir()
        val config = createTestConfig(root)

        writeCorpus(
            root = root,
            datasetName = "ircot_iterative_ds",
            documents =
                listOf(
                    mapOf(
                        "title" to "Project Alpha",
                        "text" to "Project Alpha is based in Tokyo and led by Alice.",
                    ),
                ),
        )

        val constructionService = GraphConstructionService(config = config, rootDir = root)
        constructionService.constructGraph("ircot_iterative_ds")

        var retrievalPromptCalls = 0
        var ircotCalls = 0
        var synthesis = ""
        val qaService =
            QuestionAnsweringService(
                config = config,
                rootDir = root,
                llmClient =
                    object : LlmClient {
                        override fun complete(prompt: String): String =
                            when {
                                prompt.contains("decomposition", ignoreCase = true) || prompt.contains("decompose", ignoreCase = true) -> {
                                    """
                                    {
                                      "sub_questions": [{"sub-question": "Who leads Project Alpha?"}],
                                      "involved_types": {"nodes": [], "relations": [], "attributes": []}
                                    }
                                    """.trimIndent()
                                }

                                prompt.contains("Previous Thoughts") -> {
                                    ircotCalls += 1
                                    if (ircotCalls == 1) {
                                        """
                                        Need one more hop.
                                        The new query is:
                                        Where is Project Alpha based?
                                        """.trimIndent()
                                    } else {
                                        "So the answer is: Tokyo"
                                    }
                                }

                                else -> {
                                    retrievalPromptCalls += 1
                                    if (retrievalPromptCalls == 1) {
                                        "Initial fallback answer"
                                    } else {
                                        synthesis = prompt
                                        ""
                                    }
                                }
                            }
                    },
            )

        val response =
            runBlocking {
                qaService.answerQuestion(
                    "ircot_iterative_ds",
                    "Who leads Project Alpha?",
                )
            }

        assertTrue("Question: Who leads Project Alpha?" in synthesis && "=== Final Chunks ===" in synthesis, synthesis)
        assertEquals("Tokyo", response.answer)
        assertTrue(ircotCalls >= 2)
        assertEquals(2, response.reasoningSteps.count { it.type == "ircot_step" })
    }

    @Test
    fun `answer question terminates ircot on repeated query after normalization`() {
        val root = createRootDir()
        val config = createTestConfig(root)
        config.overrideConfig(mapOf("retrieval" to mapOf("agent" to mapOf("max_steps" to 4))))

        writeCorpus(
            root = root,
            datasetName = "ircot_repeat_query_ds",
            documents =
                listOf(
                    mapOf(
                        "title" to "Project Alpha",
                        "text" to "Alice leads Project Alpha.",
                    ),
                ),
        )

        val constructionService = GraphConstructionService(config = config, rootDir = root)
        constructionService.constructGraph("ircot_repeat_query_ds")

        var retrievalPromptCalls = 0
        var ircotCalls = 0
        val qaService =
            QuestionAnsweringService(
                config = config,
                rootDir = root,
                llmClient =
                    object : LlmClient {
                        override fun complete(prompt: String): String =
                            when {
                                prompt.contains("decomposition", ignoreCase = true) || prompt.contains("decompose", ignoreCase = true) -> {
                                    """
                                    {
                                      "sub_questions": [{"sub-question": "Who leads Project Alpha?"}],
                                      "involved_types": {"nodes": [], "relations": [], "attributes": []}
                                    }
                                    """.trimIndent()
                                }

                                prompt.contains("Previous Thoughts") -> {
                                    ircotCalls += 1
                                    if (ircotCalls ==
                                        1
                                    ) {
                                        "The new query is: Who wrote `Project Alpha`?"
                                    } else {
                                        "The new query is: who leads project alpha?   "
                                    }
                                }

                                else -> {
                                    retrievalPromptCalls += 1
                                    if (retrievalPromptCalls == 1) {
                                        "Seed answer from initial context."
                                    } else {
                                        ""
                                    }
                                }
                            }
                    },
            )

        val response =
            runBlocking {
                qaService.answerQuestion(
                    "ircot_repeat_query_ds",
                    "Who leads Project Alpha?",
                )
            }

        assertEquals("Seed answer from initial context.", response.answer)
        assertEquals(2, ircotCalls)
        assertEquals(
            listOf("Who leads Project Alpha?", "Who wrote `Project Alpha`?"),
            response.reasoningSteps
                .filter {
                    it.type ==
                        "ircot_step"
                }.map { it.question },
        )
    }

    @Test
    fun `question decomposition reads the configured dataset ontology and retains literal input`() {
        val root = createRootDir()
        val config = createTestConfig(root)
        val schema = root.resolve("custom-ontology.json")
        Files.writeString(schema, """{"Nodes":["CustomType"]}""")
        config.overrideConfig(mapOf("datasets" to mapOf("custom" to mapOf("schema_path" to schema.fileName.toString()))))
        val graph = root.resolve("output/graphs/custom_new.json")
        Files.createDirectories(graph.parent)
        Files.writeString(graph, "[]")
        val prompts = mutableListOf<String>()
        val model =
            object : LlmClient {
                override fun complete(prompt: String): String {
                    prompts += prompt
                    return ""
                }
            }
        val service = QuestionAnsweringService(config, root, model)
        runBlocking {
            assertFailsWith<IllegalArgumentException> { service.answerQuestion("absent", "  ") }
            service.answerQuestion("custom", "  Who is {context}?  ")
        }
        assertTrue("CustomType" in prompts.first() && "Who is {context}?" in prompts.first())
    }

    @Test
    fun `answer question throws when no graph artifacts exist`() {
        val root = createRootDir()
        val config = createTestConfig(root)
        val qaService =
            QuestionAnsweringService(
                config = config,
                rootDir = root,
                llmClient = createMockLlmClient(),
            )

        assertFailsWith<GraphArtifactNotFoundException> {
            runBlocking {
                qaService.answerQuestion("absent_ds", "Any question")
            }
        }
    }

    @Test
    fun `provider failure does not turn an evidence excerpt into an answer`() {
        val root = createRootDir()
        val config = createTestConfig(root)
        config.overrideConfig(mapOf("triggers" to mapOf("mode" to "noagent")))
        writeCorpus(root, "outage_ds", listOf(mapOf("title" to "A", "text" to "Evidence for this question.")))
        GraphConstructionService(config = config, rootDir = root).constructGraph("outage_ds")

        var attempts = 0
        val client =
            object : LlmClient {
                override fun complete(prompt: String): String = ""

                override fun completeStrict(prompt: String): String {
                    attempts += 1
                    error("provider unavailable")
                }
            }
        val response =
            runBlocking {
                QuestionAnsweringService(config, root, client).answerQuestion("outage_ds", "What is the evidence?")
            }
        assertEquals("unavailable", response.answerStatus)
        assertEquals("", response.answer)
        assertTrue(response.retrievedChunks.isNotEmpty())
        assertEquals(2, attempts)
    }

    @Test
    fun `initial answer remains available when final generation fails`() {
        val root = createRootDir()
        val config = createTestConfig(root)
        config.overrideConfig(mapOf("triggers" to mapOf("mode" to "agent")))
        writeCorpus(root, "fallback_ds", listOf(mapOf("title" to "A", "text" to "Evidence for this question.")))
        GraphConstructionService(config = config, rootDir = root).constructGraph("fallback_ds")

        var attempts = 0
        val client =
            object : LlmClient {
                override fun complete(prompt: String): String = ""

                override fun completeStrict(prompt: String): String =
                    if (++attempts == 1) "Initial grounded answer" else error("provider unavailable")
            }
        val response = runBlocking { QuestionAnsweringService(config, root, client).answerQuestion("fallback_ds", "What is the evidence?") }
        assertEquals("fallback", response.answerStatus)
        assertEquals("Initial grounded answer", response.answer)
        assertTrue(response.retrievedChunks.isNotEmpty())
    }

    @Test
    fun `backend context numbers and separates ten chunks and returns the evidence used by reflection`() {
        val root = createRootDir()
        val config = createTestConfig(root)
        config.overrideConfig(mapOf("triggers" to mapOf("mode" to "agent"), "retrieval" to mapOf("agent" to mapOf("enableIrcot" to true))))
        val graph = root.resolve("output/graphs/sample_new.json")
        graph.parent.createDirectories()
        Files.writeString(graph, "[]")
        val chunks = root.resolve("output/chunks/sample.txt")
        chunks.parent.createDirectories()
        Files.writeString(chunks, (1..12).joinToString("\n") { "id: c$it\tChunk: Project evidence $it" })
        val prompts = mutableListOf<String>()
        val client =
            object : LlmClient {
                override fun complete(prompt: String): String = ""

                override fun completeStrict(prompt: String): String {
                    prompts += prompt
                    return if (prompts.size == 1) "Initial answer" else "So the answer is: Verified answer"
                }
            }
        val response =
            runBlocking {
                QuestionAnsweringService(config, root, client, IrcotPromptSource.BACKEND).answerQuestion("sample", "Project evidence")
            }
        assertEquals("Verified answer", response.answer)
        assertEquals(2, prompts.size)
        assertEquals(10, response.retrievedChunks.size)
        val expected = response.retrievedChunks.mapIndexed { i, text -> "[Chunk ${i + 1}] $text" }.joinToString("\n---\n")
        for (prompt in prompts) {
            assertTrue("=== Chunks ===\n$expected" in prompt && "[Chunk 11]" !in prompt)
        }
    }

    @Test
    fun `noagent uses the initial context once and keeps empty retrieval notices out of evidence`() {
        val root = createRootDir()
        val config = createTestConfig(root)
        config.overrideConfig(mapOf("triggers" to mapOf("mode" to "noagent")))
        val graph = root.resolve("output/graphs/sample_new.json")
        graph.parent.createDirectories()
        Files.writeString(graph, "[]")
        val prompts = mutableListOf<String>()
        val client =
            object : LlmClient {
                override fun complete(prompt: String): String = ""

                override fun completeStrict(prompt: String): String {
                    prompts += prompt
                    return "Unknown"
                }
            }
        val response = runBlocking { QuestionAnsweringService(config, root, client).answerQuestion("sample", "Who leads Project Alpha?") }
        assertTrue("=== Triples ===\nNo relevant information found\n=== Chunks ===\nNo relevant chunks found" in prompts.single())
        assertEquals("generated", response.answerStatus)
        assertEquals("Unknown", response.answer)
        assertTrue(response.retrievedChunks.isEmpty() && response.retrievedTriples.isEmpty())
    }

    @Test
    fun `generation steps exclude evidence that exceeds the prompt budget`() {
        val root = createRootDir()
        val config = createTestConfig(root)
        config.overrideConfig(
            mapOf(
                "triggers" to mapOf("mode" to "agent"),
                "retrieval" to mapOf("maxPromptTokens" to 1, "agent" to mapOf("enableIrcot" to true)),
            ),
        )
        writeCorpus(root, "tight_budget_ds", listOf(mapOf("title" to "A", "text" to "Evidence for this question.")))
        GraphConstructionService(config = config, rootDir = root).constructGraph("tight_budget_ds")
        val client =
            object : LlmClient {
                override fun complete(prompt: String): String = ""

                override fun completeStrict(prompt: String): String = error("Generation should not receive an over-budget prompt")
            }
        val response =
            runBlocking {
                QuestionAnsweringService(config, root, client).answerQuestion("tight_budget_ds", "What is the evidence?")
            }
        val initial = response.reasoningSteps.single { it.type == "initial_answer" }
        val reasoning = response.reasoningSteps.single { it.type == "ircot_step" }
        for (step in listOf(initial, reasoning)) {
            assertEquals(0, step.triplesCount)
            assertEquals(0, step.chunksCount)
            assertTrue(step.triples.isEmpty())
            assertTrue(step.chunkContents.isEmpty())
        }
        assertTrue(response.reasoningSteps.any { it.type == "sub_question" && it.chunksCount > 0 })
    }

    @Test
    fun `generation cancellation propagates without attempting fallback`() {
        val root = createRootDir()
        val config = createTestConfig(root)
        writeCorpus(root, "cancel_ds", listOf(mapOf("title" to "A", "text" to "Evidence for this question.")))
        GraphConstructionService(config = config, rootDir = root).constructGraph("cancel_ds")
        var attempts = 0
        val client =
            object : LlmClient {
                override fun complete(prompt: String): String = ""

                override fun completeStrict(prompt: String): String {
                    attempts += 1
                    throw CancellationException("generation cancelled")
                }
            }

        assertFailsWith<CancellationException> {
            runBlocking { QuestionAnsweringService(config, root, client).answerQuestion("cancel_ds", "What is the evidence?") }
        }
        assertEquals(1, attempts)
    }

    private fun createMockLlmClient(): LlmClient =
        object : LlmClient {
            override fun complete(prompt: String): String =
                when {
                    prompt.contains("decomposition", ignoreCase = true) ||
                        prompt.contains("decompose", ignoreCase = true) -> {
                        """
                        {
                          "sub_questions": [
                            {"sub-question": "Sub-question 1"},
                            {"sub-question": "Sub-question 2"}
                          ]
                        }
                        """.trimIndent()
                    }

                    prompt.contains("thought") || prompt.contains("step") -> {
                        "Step reasoning details with thought process."
                    }

                    else -> {
                        "Mocked deterministic answer."
                    }
                }
        }

    private fun createTestConfig(root: Path): ConfigManager {
        val config = ConfigManager("config/base_config.json")
        config.overrideConfig(
            mapOf(
                "construction" to
                    mapOf(
                        "chunk_size" to 64,
                        "overlap" to 16,
                        "datasets_no_chunk" to emptyList<String>(),
                    ),
                "output" to
                    mapOf(
                        "base_dir" to root.resolve("output").toString(),
                        "graphs_dir" to root.resolve("output/graphs").toString(),
                        "chunks_dir" to root.resolve("output/chunks").toString(),
                        "logs_dir" to root.resolve("output/logs").toString(),
                    ),
                "retrieval" to
                    mapOf(
                        "cache_dir" to root.resolve("retriever/faiss_cache_new").toString(),
                    ),
            ),
        )
        return config
    }

    private fun writeCorpus(
        root: Path,
        datasetName: String,
        documents: List<Map<String, String>>,
    ) {
        val corpusDir = root.resolve("data/uploaded/$datasetName")
        corpusDir.createDirectories()
        mapper.writerWithDefaultPrettyPrinter().writeValue(corpusDir.resolve("corpus.json").toFile(), documents)
    }

    private fun createRootDir(): Path = Files.createTempDirectory("youtu-graphrag-question-answering-test")
}
