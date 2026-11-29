package hipporag.llm

import dev.langchain4j.data.message.AiMessage
import dev.langchain4j.data.message.ChatMessage
import dev.langchain4j.model.chat.ChatModel
import dev.langchain4j.model.chat.request.ChatRequest
import dev.langchain4j.model.chat.response.ChatResponse
import dev.langchain4j.model.openaiofficial.OpenAiOfficialChatModel
import dev.langchain4j.model.openaiofficial.OpenAiOfficialChatRequestParameters
import hipporag.utils.Message
import io.mockk.every
import io.mockk.mockk
import io.mockk.slot
import io.mockk.verify
import shared.llm.supportsTemperature
import kotlin.test.Test
import kotlin.test.assertEquals

class LangChainChatLLMTest {
    @Test
    fun recognitionBudgetIsSentOnTheActualRequest() {
        val response = ChatResponse.builder().aiMessage(AiMessage.from("ok")).build()
        for (model in listOf(mockk<ChatModel>(), mockk<OpenAiOfficialChatModel>())) {
            val request = slot<ChatRequest>()
            every { model.chat(capture(request)) } returns response
            LangChainChatLLM(model).inferWithMaxTokens(listOf(Message("user", "filter")), 512)
            val parameters = request.captured.parameters()
            val limit =
                if (model is OpenAiOfficialChatModel) {
                    OpenAiOfficialChatRequestParameters.EMPTY
                        .overrideWith(
                            parameters,
                        ).maxCompletionTokens()
                } else {
                    parameters.maxOutputTokens()
                }
            assertEquals(512, limit)
        }
    }

    @Test
    fun inferUsesConfiguredModelWithoutFallback() {
        val model = mockk<ChatModel>()
        val response =
            ChatResponse
                .builder()
                .aiMessage(AiMessage.from("response"))
                .build()

        every { model.chat(any<List<ChatMessage>>()) } returns response

        val llm = LangChainChatLLM(model)

        val result = llm.infer(listOf(Message("user", "hello")))

        assertEquals("response", result.response)
        verify(exactly = 1) { model.chat(any<List<ChatMessage>>()) }
    }

    @Test
    fun supportsTemperatureUsesConfiguredModelMap() {
        assertEquals(false, supportsTemperature("gpt-5-mini"))
        assertEquals(true, supportsTemperature("gpt-4o-mini"))
        assertEquals(true, supportsTemperature("unknown-model"))
    }
}
