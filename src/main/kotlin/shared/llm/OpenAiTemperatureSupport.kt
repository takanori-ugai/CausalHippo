package shared.llm

private val openAiModelTemperatureSupport =
    mapOf(
        // With its default reasoning effort, Luna does not accept a temperature override.
        "gpt-6-luna" to false,
        "gpt-5-mini" to false,
        "gpt-4o-mini" to true,
    )

/**
 * Returns whether the OpenAI-compatible [modelName] supports configuring a temperature value.
 *
 * Unknown models default to `true` to preserve backward-compatible behavior.
 */
fun supportsTemperature(modelName: String): Boolean = openAiModelTemperatureSupport[modelName.lowercase()] ?: true
