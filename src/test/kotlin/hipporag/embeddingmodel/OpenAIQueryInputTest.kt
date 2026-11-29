package hipporag.embeddingmodel

import com.sun.net.httpserver.HttpServer
import hipporag.config.BaseConfig
import hipporag.prompts.getQueryInstruction
import tools.jackson.module.kotlin.jacksonObjectMapper
import java.net.InetSocketAddress
import java.util.concurrent.CopyOnWriteArrayList
import kotlin.test.Test
import kotlin.test.assertEquals

class OpenAIQueryInputTest {
    @Test
    fun sendsPythonInputsInBoundedBatchesAndAlignsVectorsWithQuestions() {
        val mapper = jacksonObjectMapper()
        val received = CopyOnWriteArrayList<List<String>>()
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/v1/embeddings") { exchange ->
            val inputs = mapper.readTree(exchange.requestBody)["input"].values().map { it.asString() }
            received.add(inputs)
            val rows = inputs.indices.reversed().map { mapOf("index" to it, "embedding" to listOf(it + 1.0, 0.0), "object" to "embedding") }
            val body = mapper.writeValueAsBytes(mapOf("object" to "list", "model" to "test", "data" to rows))
            exchange.responseHeaders.add("Content-Type", "application/json")
            exchange.sendResponseHeaders(200, body.size.toLong())
            exchange.responseBody.use { it.write(body) }
        }
        server.start()
        try {
            val config =
                BaseConfig(
                    openAiApiKey = "test",
                    embeddingBaseUrl = "http://127.0.0.1:${server.address.port}/v1",
                    embeddingBatchSize = 2,
                )
            val model = LangChainEmbeddingFactory().create(config, "test")
            val questions = listOf("  東京\nは？  ", "", " \t")
            for (route in listOf("query_to_fact", "query_to_passage")) {
                val vectors = model.batchEncode(questions, getQueryInstruction(route))
                assertEquals(listOf(1.0, 2.0, 1.0), vectors.map { it.first() })
            }
            val batches = listOf(listOf("  東京 は？  ", " "), listOf(" \t"))
            model.batchEncode(listOf("Title\nBody"))
            assertEquals(batches + batches + listOf(listOf("Title\nBody")), received.toList())
        } finally {
            server.stop(0)
        }
    }
}
