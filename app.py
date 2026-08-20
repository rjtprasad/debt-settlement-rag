from rag.graph import ask_question


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    question = input(
        "\nAsk your question: "
    )

    answer = ask_question(
        question
    )

    print("\n==============================")
    print("FINAL ANSWER")
    print("==============================")

    print(answer)
