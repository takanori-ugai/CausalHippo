package hipporag.embeddingmodel

import hipporag.config.BaseConfig
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertIs

class LangChainEmbeddingFactoryTest {
    private val factory = LangChainEmbeddingFactory()

    @Test
    fun resolvesOllamaByPortOrNameAndHonorsTheModelOverride() {
        val inferred = BaseConfig(embeddingBaseUrl = "http://127.0.0.1:11434")
        assertEquals("ollama" to "base", LangChainEmbeddingFactory.embeddingIdentity(inferred, "base"))
        assertIs<LangChainEmbeddingModel>(factory.create(inferred, "base"))
        val explicit = BaseConfig(embeddingProvider = "OLLAMA", ollamaEmbeddingModelName = "alternate")
        assertEquals("ollama" to "alternate", LangChainEmbeddingFactory.embeddingIdentity(explicit, "base"))
        assertIs<LangChainEmbeddingModel>(factory.create(explicit, "base"))
    }

    @Test
    fun geminiAliasesOverrideAnOllamaPortAndAcceptADefaultEndpoint() {
        for (alias in listOf("GEMINI", "google", "google_gemini")) {
            val config = BaseConfig(embeddingProvider = alias, openAiApiKey = "unit-test", embeddingBaseUrl = "http://localhost:11434")
            assertEquals("gemini" to "base", LangChainEmbeddingFactory.embeddingIdentity(config, "base"))
            assertIs<LangChainEmbeddingModel>(factory.create(config, "base"))
        }
        assertIs<LangChainEmbeddingModel>(factory.create(BaseConfig(embeddingProvider = "gemini", openAiApiKey = "unit-test"), "base"))
    }

    @Test
    fun distinguishesUnknownProvidersFromExplicitlyUnsupportedProviders() {
        val config = BaseConfig(embeddingProvider = "custom", openAiApiKey = "unit-test")
        assertIs<OpenAIEmbeddingModel>(factory.create(config, "base"))
        assertEquals("openai" to "base", LangChainEmbeddingFactory.embeddingIdentity(config.copy(embeddingBaseUrl = "invalid URI"), "base"))
        assertFailsWith<IllegalStateException> { factory.create(config.copy(embeddingProvider = "contriever"), "base") }
    }
}
