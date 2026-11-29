package hipporag.embeddingmodel

import com.openai.client.okhttp.OpenAIOkHttpClient
import dev.langchain4j.model.googleai.GoogleAiEmbeddingModel
import dev.langchain4j.model.ollama.OllamaEmbeddingModel
import hipporag.config.BaseConfig
import io.github.oshai.kotlinlogging.KotlinLogging
import java.net.URI

/**
 * Builds provider-specific embedding models based on [BaseConfig].
 */
class LangChainEmbeddingFactory : EmbeddingModelFactory {
    private val logger = KotlinLogging.logger {}
    private val defaultGeminiBaseUrl = "https://generativelanguage.googleapis.com/v1beta/openai"

    /**
     * Creates a provider adapter implementing [BaseEmbeddingModel].
     */
    override fun create(
        globalConfig: BaseConfig,
        embeddingModelName: String,
    ): BaseEmbeddingModel {
        val provider = globalConfig.embeddingProvider?.lowercase()
        val unsupportedProviders =
            setOf(
                "cohere",
                "contriever",
                "gritlm",
                "nvembedv2",
                "nv-embed-v2",
                "transformers",
                "vllm",
                "vllm_offline",
                "vllm-offline",
                "huggingface",
                "azure",
            )

        if (provider in unsupportedProviders) {
            error(
                "Embedding provider '$provider' is not supported in the Kotlin port yet. " +
                    "Supported providers: OpenAI-compatible (default), " +
                    "and Ollama (set embeddingProvider=ollama or use an Ollama base URL).",
            )
        } else if (provider != null && provider !in setOf("openai", "ollama", "gemini", "google", "google_gemini")) {
            logger.warn { "Unknown embedding provider '$provider'. Falling back to OpenAI-compatible settings." }
        }
        val (resolvedProvider, modelName) = embeddingIdentity(globalConfig, embeddingModelName)
        return when (resolvedProvider) {
            "ollama" -> {
                val baseUrl =
                    globalConfig.ollamaBaseUrl
                        ?: globalConfig.embeddingBaseUrl
                        ?: "http://localhost:11434"
                val delegate =
                    OllamaEmbeddingModel
                        .builder()
                        .baseUrl(baseUrl)
                        .modelName(modelName)
                        .build()
                LangChainEmbeddingModel(delegate)
            }

            "gemini" -> {
                val apiKey =
                    globalConfig.openAiApiKey
                        ?: System.getenv("GEMINI_API_KEY")
                        ?: System.getenv("OPENAI_API_KEY")
                        ?: error("Gemini API key not found. Set GEMINI_API_KEY/OPENAI_API_KEY or openAiApiKey in config.")
                val builder =
                    GoogleAiEmbeddingModel
                        .builder()
                        .apiKey(apiKey)
                        .modelName(embeddingModelName)
                builder.baseUrl(globalConfig.embeddingBaseUrl ?: defaultGeminiBaseUrl)
                LangChainEmbeddingModel(builder.build())
            }

            else -> {
                val apiKey =
                    globalConfig.openAiApiKey ?: System.getenv("OPENAI_API_KEY")
                        ?: error("OpenAI API key not found. Set openAiApiKey in config or OPENAI_API_KEY env var.")
                val builder = OpenAIOkHttpClient.builder().apiKey(apiKey)
                globalConfig.embeddingBaseUrl?.let { builder.baseUrl(it) }
                OpenAIEmbeddingModel(builder.build(), embeddingModelName, globalConfig.embeddingBatchSize)
            }
        }
    }

    companion object {
        internal fun embeddingIdentity(
            config: BaseConfig,
            model: String = config.embeddingModelName,
        ): Pair<String, String> {
            val provider = config.embeddingProvider?.lowercase()
            if (provider in setOf("gemini", "google", "google_gemini")) return "gemini" to model
            val ollama = provider == "ollama" || runCatching { URI(config.embeddingBaseUrl.orEmpty()).port == 11434 }.getOrDefault(false)
            return if (ollama) "ollama" to (config.ollamaEmbeddingModelName ?: model) else "openai" to model
        }
    }
}
