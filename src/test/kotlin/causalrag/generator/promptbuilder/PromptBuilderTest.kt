package causalrag.generator.promptbuilder

import shared.chunking.countTokensWithJTokKit
import java.nio.file.Files
import kotlin.test.Test
import kotlin.test.assertContains
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

class PromptBuilderTest {
    private val query = "What causes coastal flooding?"
    private val passages =
        listOf(
            "Climate change causes rising sea levels.",
            "Rising sea levels lead to coastal flooding.",
        )
    private val causalPaths =
        listOf(
            listOf("Climate change", "Rising sea levels", "Coastal flooding"),
        )
    private val causalGraphSummary = "Climate change increases flood risk through sea level rise."

    private fun buildTestPrompt(templateStyle: String): String =
        buildPrompt(
            query = query,
            passages = passages,
            causalPaths = causalPaths,
            causalGraphSummary = causalGraphSummary,
            templateStyle = templateStyle,
        )

    @Test
    fun buildPromptFallsBackToDefaultJteTemplateForBasicStyle() {
        val prompt = buildTestPrompt("basic")

        assertContains(prompt, "You are a causal reasoning assistant. Answer the following question using:")
        assertContains(prompt, "Relevant causal relationships:")
        assertContains(prompt, "Climate change → Rising sea levels → Coastal flooding")
        assertContains(prompt, "Question: What causes coastal flooding?")
        assertContains(prompt, "Answer (explain the causal relationships that lead to your conclusion):")
        assertTrue("No explanation" !in prompt)
    }

    @Test
    fun basicIncludesTheQuerySpecificOverview() {
        val llm = io.mockk.mockk<causalrag.generator.llm.LLMInterface>()
        io.mockk.every { llm.generate(any(), any(), any(), any(), any(), any()) } returns "Higher seas increase flood risk."
        val prompt = buildPrompt(query, passages, causalPaths, templateStyle = "basic", llmInterface = llm)
        assertContains(prompt, "Causal overview: Higher seas increase flood risk.")
        assertContains(prompt, "Question: $query")
    }

    @Test
    fun musiqueKeepsItsShortAnswerInstructionInBothRenderers() {
        val directory =
            java.nio.file.Files
                .createTempDirectory("causal-fallback")
        try {
            for (dir in listOf(null, directory.toString())) {
                val prompt = buildPrompt(query, passages, causalPaths, templateStyle = "detailed_musique", templatesDir = dir)
                assertContains(prompt, "Return only the shortest possible answer span.")
                assertTrue(prompt.trimEnd().endsWith("Final answer:"))
            }
            java.nio.file.Files
                .writeString(directory.resolve("causal_prompt.jte"), "@param String query\nGeneric")
            java.nio.file.Files
                .writeString(directory.resolve("causal_prompt_custom.txt"), "Specific {{ query }}")
            assertEquals("Specific $query", buildPrompt(query, passages, templateStyle = "custom", templatesDir = directory.toString()))
        } finally {
            directory.toFile().deleteRecursively()
        }
    }

    @Test
    fun buildPromptUsesStructuredTemplateStyle() {
        val prompt = buildTestPrompt("structured")

        assertContains(prompt, "You are a causal reasoning assistant that explains complex relationships between concepts.")
        assertContains(prompt, "Relevant causal pathways:")
        assertContains(prompt, "Climate change → Rising sea levels → Coastal flooding")
        assertContains(prompt, "Causal graph structure: Climate change increases flood risk through sea level rise.")
        assertContains(prompt, "Your structured causal answer:")
    }

    @Test
    fun buildPromptUsesChainOfThoughtTemplateStyle() {
        val prompt = buildTestPrompt("chain_of_thought")

        assertContains(prompt, "You are an expert in causal reasoning who answers complex questions by tracing causal mechanisms.")
        assertContains(prompt, "CAUSAL RELATIONSHIPS TO CONSIDER:")
        assertContains(prompt, "Climate change → Rising sea levels → Coastal flooding")
        assertContains(prompt, "Global causal structure: Climate change increases flood risk through sea level rise.")
        assertContains(prompt, "STEP-BY-STEP REASONING:")
    }

    @Test
    fun buildPromptUsesExperimentsTemplateStyle() {
        val prompt = buildTestPrompt("experiments")

        assertContains(prompt, "Output requirements (strict):")
        assertContains(prompt, "\"answer\":\"<short answer span>\"")
        assertContains(prompt, "\"explanation\":\"<brief supporting evidence>\"")
        assertContains(prompt, "JSON response:")
    }

    @Test
    fun conceptsAloneDoNotAssertOrSummarizeAnEdge() {
        val llm = io.mockk.mockk<causalrag.generator.llm.LLMInterface>()
        val prompt = buildPrompt(query, passages, causalNodes = listOf("rain", "heat"), llmInterface = llm)
        assertContains(prompt, "Causal concepts: rain, heat")
        assertTrue("rain → heat" !in prompt)
        io.mockk.verify(exactly = 0) { llm.generate(any(), any(), any(), any(), any(), any()) }
    }

    @Test
    fun overviewAndExplanationsCoverEverySelectedPath() {
        val llm = io.mockk.mockk<causalrag.generator.llm.LLMInterface>()
        val paths = (1..6).map { listOf("rain $it", "flood $it") }
        io.mockk.every { llm.generate(any(), any(), any(), any(), any(), any()) } returns "Overview."
        val result = PromptBuilder(llmInterface = llm).buildBudgetedPrompt(query, passages, paths, 2_000, summarize = true)
        assertContains(result.text, "Rain 6 leads to flood 6.")
        io.mockk.verify(exactly = 1) {
            llm.generate(match { it.contains(query) && it.contains("rain 6 -> flood 6") }, 0.3, 150, false, false, false)
        }
    }

    @Test
    fun lowerRankedPassagesCannotCrowdOutTheFirstFittingCausalPath() {
        val builder = PromptBuilder()
        val budget = countTokensWithJTokKit(builder.buildPrompt(query, passages.take(1), causalPaths))
        val first = passages.first()
        val extras = (1..10).map { "evidence $it" }
        val result = builder.buildBudgetedPrompt(query, listOf(first) + extras, causalPaths, budget, summarize = false)
        assertEquals(listOf(first), result.passages)
        assertEquals(causalPaths, result.paths)
        assertEquals(budget, countTokensWithJTokKit(result.text))
    }

    @Test
    fun textTemplatesPreservePassageTextPathsAndTheirCorrespondingSummaries() {
        val directory =
            java.nio.file.Files
                .createTempDirectory("causal-text-templates")
        try {
            val llm = io.mockk.mockk<causalrag.generator.llm.LLMInterface>()
            io.mockk.every { llm.generate(any(), any(), any(), any(), any(), any()) } returns "Overview."
            val builder = PromptBuilder(llmInterface = llm, templatesDir = directory.toString())
            val result =
                builder.buildPrompt(
                    query,
                    listOf("literal {{ query }}", "source two"),
                    listOf(listOf("rain", "flood"), listOf("heat", "drought")),
                )
            assertContains(result, "[1] literal {{ query }}")
            assertContains(result, "[2] source two")
            assertContains(result, "[2] heat → drought")
            assertContains(result, "In other words: Heat leads to drought.")
        } finally {
            directory.toFile().deleteRecursively()
        }
    }

    @Test
    fun summaryRequestsStayWithinBudget() {
        val directory =
            java.nio.file.Files
                .createTempDirectory("short-causal-template")
        try {
            java.nio.file.Files
                .writeString(directory.resolve("causal_prompt.jte"), "@param String query\n\${query}")
            val model = io.mockk.mockk<causalrag.generator.llm.LLMInterface>(relaxed = true)
            val builder = PromptBuilder(templateStyle = "basic", llmInterface = model, templatesDir = directory.toString())
            val baseline = builder.buildBudgetedPrompt(query, emptyList(), causalPaths, 100, summarize = false)
            val budget = countTokensWithJTokKit(baseline.text)
            val result = builder.buildBudgetedPrompt(query, emptyList(), causalPaths, budget, summarize = true)
            assertEquals(causalPaths, result.paths)
            assertEquals(baseline.text, result.text)
            io.mockk.verify(exactly = 0) {
                model.generate(any(), any(), any(), any(), any(), any())
            }
        } finally {
            directory.toFile().deleteRecursively()
        }
    }

    @Test
    fun rejectsQuestionsThatCannotFitTheBarePrompt() {
        val builder = PromptBuilder(templateStyle = "basic")
        val failure =
            assertFailsWith<IllegalArgumentException> {
                builder.buildBudgetedPrompt(query, passages, causalPaths, 1, summarize = false)
            }
        assertContains(failure.message.orEmpty(), "exceed")
    }

    @Test
    fun summarizesLongPathsWithAndWithoutABudget() {
        val llm = io.mockk.mockk<causalrag.generator.llm.LLMInterface>()
        io.mockk.every { llm.generate(any(), any(), any(), any(), any(), any()) } returns "Short causal summary."
        val builder = PromptBuilder(templateStyle = "detailed", llmInterface = llm)
        val paths = listOf(listOf("rain", "river", "flood", "displacement"))
        val bounded = builder.buildBudgetedPrompt(query, emptyList(), paths, 1_000, summarize = true)
        assertContains(bounded.text, "Short causal summary.")
        assertContains(builder.buildPrompt(query, emptyList(), paths), "Short causal summary.")
        io.mockk.verify(exactly = 2) { llm.generate(match { it.contains("Causal path:") }, any(), any(), any(), any(), any()) }
    }

    @Test
    fun retainsUnsummarizedEvidenceWhenTheSummaryWouldExceedTheBudget() {
        val llm = io.mockk.mockk<causalrag.generator.llm.LLMInterface>()
        io.mockk.every { llm.generate(any(), any(), any(), any(), any(), any()) } returns "oversized summary ".repeat(1_000)
        val builder = PromptBuilder(templateStyle = "detailed", llmInterface = llm)
        val baseline = builder.buildBudgetedPrompt(query, passages, causalPaths, 1_000, summarize = false)
        val withSummary = builder.buildBudgetedPrompt(query, passages, causalPaths, 1_000, summarize = true)
        assertEquals(baseline, withSummary)
        io.mockk.verify(exactly = 1) { llm.generate(any(), any(), any(), any(), any(), any()) }
    }

    @Test
    fun summaryRequestWithoutPathsDoesNotCallTheModel() {
        val llm = io.mockk.mockk<causalrag.generator.llm.LLMInterface>()
        val builder = PromptBuilder(templateStyle = "detailed", llmInterface = llm)
        val result = builder.buildBudgetedPrompt(query, passages, emptyList(), 1_000, summarize = true)
        assertEquals(passages, result.passages)
        io.mockk.verify(exactly = 0) { llm.generate(any(), any(), any(), any(), any(), any()) }
    }

    @Test
    fun summaryRequestWithoutAModelKeepsOriginalEvidence() {
        val builder = PromptBuilder(templateStyle = "detailed")
        assertEquals(
            builder.buildBudgetedPrompt(query, passages, causalPaths, 1_000, summarize = false),
            builder.buildBudgetedPrompt(query, passages, causalPaths, 1_000, summarize = true),
        )
    }

    @Test
    fun budgetCountsTheRenderedPromptAndKeepsShorterEvidence() {
        val builder = PromptBuilder(templateStyle = "detailed")
        val short = passages.last()
        val usablePath = causalPaths.single()
        val budget = countTokensWithJTokKit(builder.buildPrompt(query, listOf(short), listOf(usablePath)))
        val oversized = "unrelated material ".repeat(budget)

        val result =
            builder.buildBudgetedPrompt(
                query,
                listOf(oversized, short),
                listOf(listOf(oversized, "flooding"), usablePath),
                budget,
                summarize = false,
            )

        assertEquals(listOf(short), result.passages)
        assertEquals(listOf(usablePath), result.paths)
        assertTrue(countTokensWithJTokKit(result.text) <= budget)
    }

    @Test
    fun emptyPathLoopInCustomTemplateKeepsThePassagesAndQuestion() {
        val directory = Files.createTempDirectory("causal-text-template")
        try {
            Files.writeString(
                directory.resolve("causal_prompt_custom.txt"),
                "{% for path in causal_paths %}PATH: {{ path }}{% endfor %}" +
                    "{% for passage in passages %}{{ passage }} {% endfor %}{{ query }}",
            )
            val prompt = buildPrompt(query, passages, emptyList(), templateStyle = "custom", templatesDir = directory.toString())
            assertEquals((passages + query).joinToString(" "), prompt)
        } finally {
            directory.toFile().deleteRecursively()
        }
    }
}
