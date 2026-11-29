package causalrag.generator.promptbuilder

import causalrag.causalgraph.retriever.CausalContextPath
import causalrag.generator.llm.LLMInterface
import io.github.oshai.kotlinlogging.KotlinLogging
import shared.chunking.countTokensWithJTokKit
import java.nio.file.Files
import java.nio.file.Path

private val logger = KotlinLogging.logger {}

/**
 * Builds prompts that combine retrieved passages with causal graph context.
 */
@Suppress("TooGenericExceptionCaught")
class PromptBuilder(
    templateStyle: String = "detailed",
    private val llmInterface: LLMInterface? = null,
    private val templatesDir: String? = null,
) {
    private val templateStyle = if (templatesDir == null) templateStyle.lowercase() else templateStyle
    private val jteRenderer = JtePromptRenderer(templatesDir)

    /**
     * Builds a prompt for answer generation.
     *
     * @param query User query.
     * @param passages Retrieved passages.
     * @param causalPaths Optional causal paths relevant to the query.
     * @param causalNodes Optional causal nodes relevant to the query.
     * @param causalGraphSummary Optional textual graph summary.
     * @return Rendered prompt text.
     */
    fun buildPrompt(
        query: String,
        passages: List<String>,
        causalPaths: List<List<String>>? = null,
        causalNodes: List<String>? = null,
        causalGraphSummary: String? = null,
    ): String {
        val pathSummaries =
            if (!causalPaths.isNullOrEmpty() && llmInterface != null) {
                generateCausalSummaries(causalPaths.map(::CausalContextPath), query)
            } else {
                null
            }
        val prompt = renderPrompt(query, passages, causalPaths, causalGraphSummary, pathSummaries)
        return if (causalNodes.isNullOrEmpty()) prompt else "Causal concepts: ${causalNodes.joinToString(", ")}\n\n$prompt"
    }

    internal data class BudgetedPrompt(
        val text: String,
        val passages: List<String>,
        val paths: List<List<String>>,
    )

    internal fun buildBudgetedPrompt(
        query: String,
        passages: List<String>,
        paths: List<List<String>>,
        budget: Int,
        summarize: Boolean,
    ): BudgetedPrompt = buildBudgetedContext(query, passages, paths.map(::CausalContextPath), budget, summarize)

    internal fun buildBudgetedContext(
        query: String,
        passages: List<String>,
        paths: List<CausalContextPath>,
        budget: Int,
        summarize: Boolean,
        answerInstructions: String = "",
        summaryTemperature: Double = 0.3,
    ): BudgetedPrompt {
        fun render(
            selectedPassages: List<String>,
            selectedPaths: List<CausalContextPath>,
            summaries: List<String>? = null,
        ): String {
            val prompt =
                renderPrompt(query, selectedPassages, selectedPaths.map { it.description?.let(::listOf) ?: it.nodes }, null, summaries)
            return if (answerInstructions.isEmpty()) prompt else "$answerInstructions\n\n$prompt"
        }

        val selectedPassages = mutableListOf<String>()
        val selectedPaths = mutableListOf<CausalContextPath>()
        var prompt = render(selectedPassages, selectedPaths)
        require(countTokensWithJTokKit(prompt) <= budget) { "Question and prompt template exceed the CausalRAG prompt token budget" }

        // Give both evidence sources a turn before lower-ranked items exhaust the budget.
        val remainingPassages = passages.iterator()
        val remainingPaths = paths.iterator()
        while (remainingPassages.hasNext() || remainingPaths.hasNext()) {
            for (passage in remainingPassages) {
                val candidate = render(selectedPassages + passage, selectedPaths)
                if (countTokensWithJTokKit(candidate) <= budget) {
                    selectedPassages.add(passage)
                    prompt = candidate
                    break
                }
            }
            for (path in remainingPaths) {
                val candidate = render(selectedPassages, selectedPaths + listOf(path))
                if (countTokensWithJTokKit(candidate) <= budget) {
                    selectedPaths.add(path)
                    prompt = candidate
                    break
                }
            }
        }

        if (summarize && selectedPaths.isNotEmpty() && llmInterface != null) {
            val summaries = generateCausalSummaries(selectedPaths, query, budget, summaryTemperature)
            val candidate = render(selectedPassages, selectedPaths, summaries)
            if (countTokensWithJTokKit(candidate) <= budget) prompt = candidate
        }
        return BudgetedPrompt(prompt, selectedPassages, selectedPaths.map { it.nodes })
    }

    private fun renderPrompt(
        query: String,
        passages: List<String>,
        causalPaths: List<List<String>>?,
        causalGraphSummary: String?,
        pathSummaries: List<String>?,
    ): String {
        val jteRendered =
            jteRenderer.render(
                templateStyle,
                JtePromptRenderer.Model(
                    query = query,
                    passages = passages,
                    causalPaths = causalPaths,
                    causalGraphSummary = causalGraphSummary,
                    pathSummaries = pathSummaries,
                ),
            )
        if (jteRendered != null) {
            return jteRendered
        }
        val template = loadTemplate(templateStyle)
        if (template != null) {
            val renderer = TemplateRenderer()
            return renderer.render(
                template,
                TemplateRenderer.Context(
                    query = query,
                    passages = passages,
                    causalPaths = causalPaths,
                    causalGraphSummary = causalGraphSummary,
                    pathSummaries = pathSummaries,
                ),
            )
        }
        return when (templateStyle) {
            "basic" -> buildBasicPrompt(query, passages, causalPaths, pathSummaries)
            "structured" -> buildStructuredPrompt(query, passages, causalPaths, causalGraphSummary, pathSummaries)
            "chain_of_thought" -> buildCotPrompt(query, passages, causalPaths, causalGraphSummary, pathSummaries)
            else -> buildDetailedPrompt(query, passages, causalPaths, causalGraphSummary, pathSummaries)
        }
    }

    private fun generateCausalSummaries(
        causalPaths: List<CausalContextPath>,
        query: String,
        budget: Int = Int.MAX_VALUE,
        temperature: Double = 0.3,
    ): List<String> {
        if (llmInterface == null) return emptyList()
        return try {
            val allPathsText = causalPaths.joinToString("\n") { it.description ?: it.nodes.joinToString(" -> ") }
            val overviewPrompt = """Summarize the following causal relationships as they relate to: "$query"

Causal paths:
$allPathsText

Provide a concise summary (1-2 sentences) that captures the key causal mechanisms:"""
            if (countTokensWithJTokKit(overviewPrompt) > budget) return emptyList()
            val overview = llmInterface.generate(overviewPrompt, temperature = temperature, maxTokens = 150)
            if (causalPaths.any { it.description != null }) return listOf(overview.trim())
            val summaries = mutableListOf<String>()
            summaries.add(overview.trim())
            for (path in causalPaths) {
                val pathText = path.nodes.joinToString(" -> ")
                if (path.nodes.size <= 3) {
                    summaries.add(rewriteAsNaturalLanguage(pathText))
                } else {
                    val summaryPrompt = """Convert this causal relationship path into a natural language explanation:

Causal path: $pathText

Write a concise explanation using simple natural language that maintains all the causal relationships:"""
                    if (countTokensWithJTokKit(summaryPrompt) > budget) return emptyList()
                    summaries.add(llmInterface.generate(summaryPrompt, temperature = temperature, maxTokens = 100).trim())
                }
            }
            summaries
        } catch (ex: Exception) {
            logger.error(ex) { "Error generating causal summaries" }
            emptyList()
        }
    }

    private fun rewriteAsNaturalLanguage(pathText: String): String {
        val text = pathText.replace(" -> ", " leads to ")
        val capitalized = text.replaceFirstChar { if (it.isLowerCase()) it.titlecase() else it.toString() }
        return if (capitalized.endsWith('.')) capitalized else "$capitalized."
    }

    private fun buildBasicPrompt(
        query: String,
        passages: List<String>,
        causalPaths: List<List<String>>?,
        pathSummaries: List<String>?,
    ): String {
        val builder = StringBuilder()
        builder.append("Answer the following question using the provided context.\n\n")
        if (!causalPaths.isNullOrEmpty()) {
            builder.append("Causal relationships:\n")
            if (!pathSummaries.isNullOrEmpty()) {
                if (pathSummaries.size > 1) {
                    builder.append("Overview: ").append(pathSummaries[0]).append("\n\n")
                }
                causalPaths.forEachIndexed { idx, path ->
                    builder
                        .append("[")
                        .append(idx + 1)
                        .append("] ")
                        .append(path.joinToString(" -> "))
                        .append("\n")
                    if (idx + 1 < pathSummaries.size) {
                        builder.append("   Explanation: ").append(pathSummaries[idx + 1]).append("\n")
                    }
                }
            } else {
                causalPaths.forEachIndexed { idx, path ->
                    builder
                        .append("[")
                        .append(idx + 1)
                        .append("] ")
                        .append(path.joinToString(" -> "))
                        .append("\n")
                }
            }
            builder.append("\n")
        }
        builder.append("Context:\n")
        passages.forEachIndexed { idx, p ->
            builder
                .append("[")
                .append(idx + 1)
                .append("] ")
                .append(p)
                .append("\n")
        }
        builder.append("\nQuestion: ").append(query).append("\nAnswer:")
        return builder.toString()
    }

    private fun buildDetailedPrompt(
        query: String,
        passages: List<String>,
        causalPaths: List<List<String>>?,
        causalGraphSummary: String?,
        pathSummaries: List<String>?,
    ): String {
        val builder = StringBuilder()
        builder.append(
            """
            |You are a causal reasoning assistant. Answer the following question using:
            |1. The provided context passages
            |2. The causal relationships between concepts
            |3. Your understanding of how causes lead to effects
            |
            |Ensure your answer reflects the causal mechanisms described in the context.
            """.trimMargin(),
        )
        if (!causalPaths.isNullOrEmpty()) {
            if (!pathSummaries.isNullOrEmpty()) {
                builder.append("\nCausal overview: ").append(pathSummaries[0]).append("\n")
            }
            builder.append("\nRelevant causal relationships:\n")
            causalPaths.forEachIndexed { idx, path ->
                builder
                    .append("[")
                    .append(idx + 1)
                    .append("] ")
                    .append(path.joinToString(" -> "))
                    .append("\n")
                if (!pathSummaries.isNullOrEmpty() && idx + 1 < pathSummaries.size) {
                    builder.append("   In other words: ").append(pathSummaries[idx + 1]).append("\n")
                }
            }
            if (!causalGraphSummary.isNullOrBlank()) {
                builder.append("\nCausal graph summary: ").append(causalGraphSummary).append("\n")
            }
        }
        builder.append("\nContext passages:\n")
        passages.forEachIndexed { idx, p ->
            builder
                .append("[")
                .append(idx + 1)
                .append("] ")
                .append(p.trim())
                .append("\n")
        }
        builder.append("\nQuestion: ").append(query).append("\n\n")
        when (templateStyle) {
            "detailed_musique" -> {
                builder.append("Return only the shortest possible answer span from the context.\n\nFinal answer:")
            }

            "experiments" -> {
                builder.append("Return JSON with answer and explanation fields. Use unknown if unsupported.\n\nJSON response:")
            }

            else -> {
                builder.append("Answer (explain the causal relationships that lead to your conclusion):")
            }
        }
        return builder.toString()
    }

    private fun buildStructuredPrompt(
        query: String,
        passages: List<String>,
        causalPaths: List<List<String>>?,
        causalGraphSummary: String?,
        pathSummaries: List<String>?,
    ): String {
        val builder = StringBuilder()
        builder.append(
            """
            |You are a causal reasoning assistant that explains complex relationships between concepts.
            |For the following question, provide a structured answer that:
            |1. Identifies the key causal factors involved
            |2. Explains how these factors relate through causal mechanisms
            |3. Provides a final answer that follows from this causal chain
            |
            |Use the provided context passages and causal relationship information.
            """.trimMargin(),
        )
        if (!causalPaths.isNullOrEmpty()) {
            if (!pathSummaries.isNullOrEmpty()) {
                builder.append("\nSUMMARY OF CAUSAL MECHANISMS: ").append(pathSummaries[0]).append("\n")
            }
            builder.append("\nRelevant causal pathways:\n")
            causalPaths.forEachIndexed { idx, path ->
                builder
                    .append("[")
                    .append(idx + 1)
                    .append("] ")
                    .append(path.joinToString(" -> "))
                    .append("\n")
                if (!pathSummaries.isNullOrEmpty() && idx + 1 < pathSummaries.size) {
                    builder.append("   Natural language: ").append(pathSummaries[idx + 1]).append("\n")
                }
            }
            if (!causalGraphSummary.isNullOrBlank()) {
                builder.append("\nCausal graph structure: ").append(causalGraphSummary).append("\n")
            }
            builder.append("\nImportant: Use these causal pathways to structure your reasoning.")
        }
        builder.append("\nContext passages:\n")
        passages.forEachIndexed { idx, p ->
            builder
                .append("[")
                .append(idx + 1)
                .append("] ")
                .append(p.trim())
                .append("\n")
        }
        builder.append(
            """
            |Question: $query
            |
            |Your structured causal answer:
            |1. Causal factors:
            |2. Causal mechanisms:
            |3. Conclusion:
            """.trimMargin(),
        )
        return builder.toString()
    }

    private fun buildCotPrompt(
        query: String,
        passages: List<String>,
        causalPaths: List<List<String>>?,
        causalGraphSummary: String?,
        pathSummaries: List<String>?,
    ): String {
        val builder = StringBuilder()
        builder.append(
            """
            |You are an expert in causal reasoning who answers complex questions by tracing causal mechanisms.
            |For the question below, think step-by-step through the causal chains involved:
            |
            |1. First identify all key concepts from the question
            |2. For each causal relationship relevant to these concepts:
            |   - Examine what causes what
            |   - Consider the strength and direction of the relationship
            |   - Look for mediators and moderators of the relationship
            |3. Then trace through the most plausible causal paths
            |4. Finally, synthesize these relationships into a cohesive explanation
            |
            |Reference only information from the provided context and causal relationships.
            """.trimMargin(),
        )
        if (!causalPaths.isNullOrEmpty()) {
            if (!pathSummaries.isNullOrEmpty()) {
                builder.append("\nKEY INSIGHT ABOUT THESE CAUSAL MECHANISMS: ").append(pathSummaries[0]).append("\n")
            }
            builder.append("\nCAUSAL RELATIONSHIPS TO CONSIDER:\n")
            causalPaths.forEachIndexed { idx, path ->
                builder
                    .append("[")
                    .append(idx + 1)
                    .append("] ")
                    .append(path.joinToString(" -> "))
                    .append("\n")
                if (!pathSummaries.isNullOrEmpty() && idx + 1 < pathSummaries.size) {
                    builder.append("   Explanation: ").append(pathSummaries[idx + 1]).append("\n")
                }
            }
            if (!causalGraphSummary.isNullOrBlank()) {
                builder.append("\nGlobal causal structure: ").append(causalGraphSummary).append("\n")
            }
        }
        builder.append("\nREFERENCE CONTEXTS:\n")
        passages.forEachIndexed { idx, p ->
            builder
                .append("[")
                .append(idx + 1)
                .append("] ")
                .append(p.trim())
                .append("\n")
        }
        builder.append(
            """
            |QUESTION: $query
            |
            |STEP-BY-STEP REASONING:
            |1) Key concepts in this question are:
            |2) Relevant causal relationships from the context:
            |3) Tracing the causal chain:
            |4) Therefore, the answer is:
            """.trimMargin(),
        )
        return builder.toString()
    }

    private fun loadTemplate(style: String): String? {
        require(style.matches(Regex("[a-zA-Z0-9_]+"))) { "Invalid template style: $style" }
        val filename = "causal_prompt_$style.txt"
        val fallback = "causal_prompt.txt"
        val fromDir =
            templatesDir?.let { dir ->
                val primary = Path.of(dir, filename)
                val fallbackPath = Path.of(dir, fallback)
                when {
                    Files.exists(primary) -> Files.readString(primary)
                    Files.exists(fallbackPath) -> Files.readString(fallbackPath)
                    else -> null
                }
            }
        if (fromDir != null) return fromDir

        val classLoader = javaClass.classLoader
        return classLoader
            .getResourceAsStream("causalrag/templates/$filename")
            ?.bufferedReader()
            ?.use { it.readText() }
            ?: classLoader
                .getResourceAsStream("causalrag/templates/$fallback")
                ?.bufferedReader()
                ?.use { it.readText() }
    }
}

/**
 * Convenience wrapper for constructing a [PromptBuilder] and rendering a prompt in one call.
 *
 * @param query User query.
 * @param passages Retrieved passages.
 * @param causalPaths Optional causal paths relevant to the query.
 * @param causalNodes Optional causal nodes relevant to the query.
 * @param causalGraphSummary Optional textual graph summary.
 * @param templateStyle Prompt template style.
 * @param llmInterface Optional LLM used for path summarization.
 * @param templatesDir Optional template override directory.
 * @return Rendered prompt text.
 */
fun buildPrompt(
    query: String,
    passages: List<String>,
    causalPaths: List<List<String>>? = null,
    causalNodes: List<String>? = null,
    causalGraphSummary: String? = null,
    templateStyle: String = "detailed",
    llmInterface: LLMInterface? = null,
    templatesDir: String? = null,
): String {
    val builder =
        PromptBuilder(
            templateStyle = templateStyle,
            llmInterface = llmInterface,
            templatesDir = templatesDir,
        )
    return builder.buildPrompt(query, passages, causalPaths, causalNodes, causalGraphSummary)
}
