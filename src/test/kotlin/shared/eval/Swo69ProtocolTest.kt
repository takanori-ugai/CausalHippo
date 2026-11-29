package shared.eval

import com.knuddels.jtokkit.Encodings
import com.knuddels.jtokkit.api.EncodingType
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class Swo69ProtocolTest {
    @Test
    fun `every method uses at most five passages and a common token budget`() {
        val passages = (1..6).map { "Document $it" }
        assertEquals(passages.take(5), Swo69Protocol.evidence(passages))
        val bounded = Swo69Protocol.evidence(listOf("first", " second".repeat(5000), "third"))
        val encoding = Encodings.newLazyEncodingRegistry().getEncoding(EncodingType.CL100K_BASE)
        assertEquals(2, bounded.size)
        assertTrue(encoding.countTokens(bounded.joinToString("\n\n")) <= 4000)
    }
}
