package hipporag.llm

import dev.langchain4j.data.message.AiMessage
import dev.langchain4j.data.message.ChatMessage
import dev.langchain4j.data.message.SystemMessage
import dev.langchain4j.data.message.UserMessage
import dev.langchain4j.model.chat.ChatModel
import dev.langchain4j.model.chat.request.ChatRequest
import dev.langchain4j.model.chat.response.ChatResponse
import dev.langchain4j.model.openaiofficial.OpenAiOfficialChatModel
import dev.langchain4j.model.openaiofficial.OpenAiOfficialChatRequestParameters
import hipporag.utils.LlmResult
import hipporag.utils.Message

/**
 * Adapter for LangChain4j chat models to the [BaseLLM] interface.
 */
class LangChainChatLLM(
    private val model: ChatModel,
) : TokenLimitedLLM {
    override fun infer(messages: List<Message>): LlmResult = toResult(model.chat(messages.map(::toChatMessage)))

    override fun inferWithMaxTokens(
        messages: List<Message>,
        maxTokens: Int,
    ): LlmResult {
        val request = ChatRequest.builder().messages(messages.map(::toChatMessage))
        if (model is OpenAiOfficialChatModel) {
            request.parameters(OpenAiOfficialChatRequestParameters.builder().maxCompletionTokens(maxTokens).build())
        } else {
            request.maxOutputTokens(maxTokens)
        }
        return toResult(model.chat(request.build()))
    }

    private fun toResult(response: ChatResponse): LlmResult {
        val aiMessage = response.aiMessage()
        val responseText = aiMessage.text()

        val metadata = mutableMapOf<String, Any>()
        response.finishReason()?.let { metadata["finish_reason"] = it.name.lowercase() }
        val tokenUsage = response.tokenUsage()
        if (tokenUsage != null) {
            metadata["prompt_tokens"] = tokenUsage.inputTokenCount()
            metadata["completion_tokens"] = tokenUsage.outputTokenCount()
            metadata["total_tokens"] = tokenUsage.totalTokenCount()
        }

        return LlmResult(response = responseText ?: "", metadata = metadata)
    }

    private fun toChatMessage(message: Message): ChatMessage =
        when (message.role.lowercase()) {
            "system" -> SystemMessage.from(message.content)
            "assistant", "ai" -> AiMessage.from(message.content)
            "user" -> UserMessage.from(message.content)
            else -> throw IllegalArgumentException("Unsupported message role: '${message.role}'")
        }
}
