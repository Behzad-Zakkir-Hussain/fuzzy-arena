"""Simple Streamlit app comparing the 4 fuzzy matching methods."""

import html
import streamlit as st

from distances import METHODS, load_dictionary, suggest

METHOD_LABELS = {
    "levenshtein": "Levenshtein",
    "damerau_levenshtein": "Damerau-Levenshtein",
    "jaro_winkler": "Jaro-Winkler",
    "keyboard_levenshtein": "Keyboard Levenshtein",
}


def correct_sentence(text: str, dictionary: dict[str, int], method: str) -> list[tuple[str, bool]]:
    """Correct only unknown words in a sentence using the method's top-1 suggestion."""
    output = []
    for token in text.split():
        lower = token.lower()
        # Keep words that already exist in the dictionary unchanged.
        if lower in dictionary:
            output.append((token, False))
        else:
            preds = suggest(lower, dictionary, method, k=1)
            if preds and preds[0] != lower:
                output.append((preds[0], True))
            else:
                output.append((token, False))
    return output


def format_highlighted(tokens: list[tuple[str, bool]]) -> str:
    """Format sentence tokens as HTML with corrected words highlighted."""
    parts = []
    for word, changed in tokens:
        safe = html.escape(word)
        if changed:
            parts.append(f'<mark style="background:#fde047;color:#111;padding:1px 4px;border-radius:3px;">{safe}</mark>')
        else:
            parts.append(safe)
    return " ".join(parts)


def main() -> None:
    """Render the single-page Fuzzy Method Arena Streamlit demo."""
    st.set_page_config(page_title="Fuzzy Method Arena", layout="wide")
    st.title("Fuzzy Method Arena")

    dictionary = load_dictionary()
    user_input = st.text_input("Enter a misspelled word or sentence:", value="recieve").strip()

    if not user_input:
        st.info("Type a word or sentence above to see suggestions.")
        return

    cols = st.columns(len(METHODS))

    if " " in user_input:
        st.info("Input contains spaces — treating it as a sentence (only unknown words are corrected).")
        for col, method in zip(cols, METHODS):
            corrected = correct_sentence(user_input, dictionary, method)
            with col:
                st.subheader(METHOD_LABELS[method])
                st.markdown(format_highlighted(corrected), unsafe_allow_html=True)
    else:
        for col, method in zip(cols, METHODS):
            suggestions = suggest(user_input, dictionary, method, k=5)
            with col:
                st.subheader(METHOD_LABELS[method])
                for rank, word in enumerate(suggestions, start=1):
                    st.write(f"{rank}. {word}")


if __name__ == "__main__":
    main()
