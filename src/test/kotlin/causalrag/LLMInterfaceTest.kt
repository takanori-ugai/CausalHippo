package causalrag

import causalrag.generator.llm.LLMInterface
import com.sun.net.httpserver.HttpServer
import dev.langchain4j.data.message.AiMessage
import dev.langchain4j.model.chat.response.ChatResponse
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.jsonObject
import shared.llm.supportsTemperature
import java.net.InetSocketAddress
import kotlin.test.Test
import kotlin.test.assertEquals

class LLMInterfaceTest {
    @Test
    fun extractResponseTextReturnsEmptyStringWhenAiMessageTextIsMissing() {
        val response =
            ChatResponse
                .builder()
                .aiMessage(AiMessage.builder().thinking("intermediate reasoning").build())
                .build()

        val llm = LLMInterface()

        assertEquals("", llm.extractResponseText(response))
    }

    @Test
    fun ollamaRequestsUseEachCallsTemperature() {
        val temperatures = mutableListOf<Double>()
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/api/chat") { exchange ->
            val request = Json.parseToJsonElement(exchange.requestBody.bufferedReader().readText()).jsonObject
            temperatures.add(
                request
                    .getValue("options")
                    .jsonObject
                    .getValue("temperature")
                    .toString()
                    .toDouble(),
            )
            val response = """{"model":"test","message":{"role":"assistant","content":"answer"},"done":true}""".toByteArray()
            exchange.responseHeaders.set("Content-Type", "application/json")
            exchange.sendResponseHeaders(200, response.size.toLong())
            exchange.responseBody.use { it.write(response) }
        }
        server.start()
        try {
            val llm = LLMInterface(modelName = "test", provider = "ollama", baseUrl = "http://127.0.0.1:${server.address.port}")
            for (temperature in listOf(0.0, 0.7)) assertEquals("answer", llm.generate("question", temperature))
            assertEquals(listOf(0.0, 0.7), temperatures)
        } finally {
            server.stop(0)
        }
    }

    @Test
    fun supportsTemperatureMatchesKnownOpenAiModelCapabilities() {
        assertEquals(false, supportsTemperature("gpt-5-mini"))
        assertEquals(true, supportsTemperature("gpt-4o-mini"))
    }
}
