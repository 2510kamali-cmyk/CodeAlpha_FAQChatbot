"""AI FAQ Chatbot - TF-IDF + Cosine Similarity based FAQ assistant."""

import string
import datetime
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

FAQ_DATA = {
    "what is artificial intelligence": "Artificial Intelligence (AI) is a branch of computer science focused on creating systems that can perform tasks requiring human intelligence, such as reasoning, learning, and problem solving.",
    "what is ai": "Artificial Intelligence (AI) is a branch of computer science focused on creating systems that can perform tasks requiring human intelligence, such as reasoning, learning, and problem solving.",
    "what does ai mean": "Artificial Intelligence (AI) is a branch of computer science focused on creating systems that can perform tasks requiring human intelligence, such as reasoning, learning, and problem solving.",
    "explain artificial intelligence": "Artificial Intelligence (AI) is a branch of computer science focused on creating systems that can perform tasks requiring human intelligence, such as reasoning, learning, and problem solving.",
    "tell me about python": "Python is a high-level, interpreted programming language known for its simple syntax and readability, widely used in web development, data science, automation, and AI.",
    "what is python": "Python is a high-level, interpreted programming language known for its simple syntax and readability, widely used in web development, data science, automation, and AI.",
    "who developed python": "Python was created by Guido van Rossum and was first released in 1991.",
    "how to learn python": "Python can be learned through online tutorials, official documentation, hands-on practice with small projects, and by gradually building more complex applications over time.",
    "what is machine learning": "Machine Learning (ML) is a subset of AI that enables computers to learn patterns from data and improve performance on a task without being explicitly programmed for every scenario.",
    "what are the types of machine learning": "The main types of machine learning are supervised learning, unsupervised learning, and reinforcement learning, each suited to different kinds of problems and data.",
    "what is supervised learning": "Supervised learning is a type of machine learning where the model is trained on labeled data, meaning each training example is paired with the correct output.",
    "what is unsupervised learning": "Unsupervised learning is a type of machine learning where the model learns patterns from data that has no labeled outputs, such as clustering or grouping similar items.",
    "what is regression": "Regression is a supervised learning technique used to predict a continuous numerical value based on input features, such as predicting house prices from size and location.",
    "what is classification": "Classification is a supervised learning technique used to predict a category or label for an input, such as identifying whether an email is spam or not spam.",
    "what is clustering": "Clustering is an unsupervised learning technique that groups similar data points together based on shared characteristics, without using predefined labels.",
    "what is overfitting": "Overfitting occurs when a machine learning model learns the training data too well, including its noise, and performs poorly on new, unseen data.",
    "what is a dataset": "A dataset is a structured collection of data, often organized in rows and columns, used for training, testing, or analyzing machine learning models.",
    "what is training data": "Training data is the portion of a dataset used to teach a machine learning model how to recognize patterns and make accurate predictions.",
    "what is a feature in machine learning": "A feature is an individual measurable property or input variable used by a machine learning model to make predictions, such as age, price, or color.",
    "what is a model in machine learning": "A model in machine learning is a mathematical representation trained on data that can make predictions or decisions without being explicitly programmed for each task.",
    "what is the difference between ai and machine learning": "AI is the broader concept of machines performing tasks that require human-like intelligence, while machine learning is a subset of AI focused specifically on learning from data.",
    "what programming language is best for ai": "Python is widely considered the best language for AI and machine learning due to its simplicity and powerful libraries such as scikit-learn, TensorFlow, and PyTorch.",
    "what is deep learning": "Deep Learning is a subfield of machine learning that uses neural networks with many layers to automatically learn complex patterns from large amounts of data.",
    "what is a neural network": "A neural network is a computational model inspired by the human brain, made up of layers of interconnected nodes (neurons) that process and learn from data.",
    "what is tensorflow": "TensorFlow is an open-source machine learning framework developed by Google, widely used for building and training deep learning models.",
    "what is pytorch": "PyTorch is an open-source deep learning framework developed by Meta (Facebook), popular for its flexibility and ease of use in research and production.",
    "what is natural language processing": "Natural Language Processing (NLP) is a field of AI focused on enabling computers to understand, interpret, and generate human language.",
    "what is tokenization": "Tokenization is the process of breaking down text into smaller units, called tokens, such as words or phrases, used in NLP tasks.",
    "what is computer vision": "Computer Vision (CV) is a field of AI that enables computers to interpret and understand visual information from the world, such as images and videos.",
    "what is data science": "Data Science is an interdisciplinary field that uses statistics, programming, and domain knowledge to extract insights from structured and unstructured data.",
    "what skills are needed for data science": "Common skills for data science include programming (especially Python), statistics, data visualization, machine learning, and the ability to communicate insights clearly.",
    "what is big data": "Big Data refers to extremely large and complex datasets that traditional data processing tools cannot handle efficiently, often characterized by volume, velocity, and variety.",
    "what is cloud computing": "Cloud computing is the delivery of computing services, such as servers, storage, and databases, over the internet, allowing flexible and scalable access to resources.",
    "what is github": "GitHub is a web-based platform for version control and collaborative software development using Git, allowing developers to host, share, and manage code repositories.",
    "what is a pull request": "A pull request on GitHub is a way to propose changes to a repository by requesting that changes from one branch be merged into another, typically followed by a code review.",
    "what is git": "Git is a distributed version control system that allows developers to track changes in source code and collaborate efficiently on software projects.",
    "what is version control": "Version control is a system that records changes to files over time, allowing developers to track history, collaborate, and revert to previous versions when needed.",
    "what is an api": "An API (Application Programming Interface) is a set of rules that allows different software applications to communicate with each other and exchange data.",
    "what is a chatbot": "A chatbot is a software application designed to simulate conversation with human users, often using rule-based logic or AI techniques such as NLP.",
    "what is the codealpha internship": "CodeAlpha is an internship program that provides students and aspiring developers with hands-on, real-world projects to build practical skills in AI, web development, and data science.",
}

ABBREVIATIONS = {
    "ai": "artificial intelligence",
    "ml": "machine learning",
    "nlp": "natural language processing",
    "cv": "computer vision",
    "dl": "deep learning",
}

GREETING_INPUTS = {"hi", "hello", "hey", "good morning", "good afternoon", "good evening"}
GREETING_RESPONSE = ("Hello! I'm the AI FAQ Chatbot. Ask me anything about AI, Python, "
                      "Machine Learning, NLP, Data Science, GitHub, and more.")

CONFIDENCE_THRESHOLD = 0.4
TOP_MATCH_COUNT = 3

CUSTOM_STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "do", "does", "did",
    "what", "which", "who", "whom", "whose", "when", "where", "why", "how",
    "tell", "me", "about", "explain", "please", "can", "you", "of", "to",
    "in", "on", "for", "and", "or", "with", "this", "that", "it", "its",
    "mean", "meaning", "define", "definition", "i", "want", "know", "your",
}


def normalize_abbreviations(text):
    """Expand abbreviations like 'ai' -> 'artificial intelligence'."""
    words = text.split()
    return " ".join(
        ABBREVIATIONS.get(word.strip(string.punctuation), word) for word in words
    )


def preprocess_text(text):
    """Lowercase, expand abbreviations, remove punctuation/stop words."""
    if not isinstance(text, str):
        return ""

    text = normalize_abbreviations(text.lower())
    text = text.translate(str.maketrans("", "", string.punctuation))

    words = text.split()
    filtered = [w for w in words if w not in CUSTOM_STOP_WORDS]
    return " ".join(filtered if filtered else words)


def is_greeting(user_input):
    """Check whether the raw input is a simple greeting."""
    cleaned = user_input.lower().strip().translate(str.maketrans("", "", string.punctuation)).strip()
    return cleaned in GREETING_INPUTS


def get_datetime_response(user_input):
    """Return a date/time reply if the input asks for the date or time."""
    cleaned = user_input.lower().strip().translate(str.maketrans("", "", string.punctuation))
    now = datetime.datetime.now()

    if any(p in cleaned for p in ("what is the time", "current time", "what time is it")):
        return f"Bot: The current time is {now.strftime('%H:%M:%S')}."

    if any(p in cleaned for p in ("what is the date", "todays date", "current date", "what date is it")):
        return f"Bot: Today's date is {now.strftime('%Y-%m-%d')}."

    return None


def get_confidence_label(score):
    """Convert a similarity score into a confidence label."""
    if score >= 0.8:
        return "High"
    if score >= 0.5:
        return "Medium"
    return "Low"


def build_vectorizer_and_matrix(faq_questions):
    """Build a TF-IDF vectorizer and matrix from FAQ questions."""
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    return vectorizer, vectorizer.fit_transform(faq_questions)


def find_best_match(user_question, vectorizer, tfidf_matrix):
    """Return (best_index, best_score) for the closest matching FAQ."""
    similarities = cosine_similarity(
        vectorizer.transform([user_question]),
        tfidf_matrix
    )[0]

    best_index = similarities.argmax()
    return best_index, similarities[best_index]


def find_top_matches(user_question, vectorizer, tfidf_matrix, top_n=TOP_MATCH_COUNT):
    """Return the top N (index, score) FAQ matches, highest similarity first."""
    similarities = cosine_similarity(vectorizer.transform([user_question]), tfidf_matrix)[0]
    top_indices = similarities.argsort()[::-1][:top_n]
    return [(int(idx), similarities[idx]) for idx in top_indices]


def get_response(user_input, vectorizer, tfidf_matrix, faq_keys):
    """Return (response_text, was_successful) for a user question."""
    if is_greeting(user_input):
        return f"Bot: {GREETING_RESPONSE}", True

    dt_response = get_datetime_response(user_input)
    if dt_response is not None:
        return dt_response, True

    cleaned_input = preprocess_text(user_input)
    if not cleaned_input.strip():
        return "Bot: I couldn't understand that. Could you rephrase your question?", False

    best_index, best_score = find_best_match(
        cleaned_input, vectorizer, tfidf_matrix
    )
    confidence_percent = round(best_score * 100, 2)
    confidence_label = get_confidence_label(best_score)

    if best_score < CONFIDENCE_THRESHOLD:
        top_matches = [
            (idx, score) for idx, score in find_top_matches(cleaned_input, vectorizer, tfidf_matrix)
            if score > 0
        ]

        if top_matches:
            suggestions = "\n".join(
                f"{i + 1}. {faq_keys[idx]} ({round(score * 100)}%)"
                for i, (idx, score) in enumerate(top_matches)
            )
            return (
                f"Similarity Score: {best_score:.2f}\n"
                f"Confidence: {confidence_percent}% ({confidence_label})\n"
                "Bot: I don't know the exact answer.\n\n"
                f"Did you mean:\n{suggestions}"
            ), False

        return (
            f"Similarity Score: {best_score:.2f}\n"
            f"Confidence: {confidence_percent}% ({confidence_label})\n"
            "Bot: Sorry, I don't know the answer to that question."
        ), False

    matched_question = faq_keys[best_index]
    return (
        f"Matched FAQ: {matched_question}\n"
        f"Similarity Score: {best_score:.2f}\n"
        f"Confidence: {confidence_percent}% ({confidence_label})\n"
        f"Bot: {FAQ_DATA[matched_question]}"
    ), True


def display_welcome_message(faq_count):
    """Display the chatbot's welcome banner."""
    print("=" * 50)
    print("AI FAQ Chatbot")
    print("Powered by TF-IDF & Cosine Similarity")
    print("Internship Project")
    print(f"Knowledge Base Size: {faq_count} FAQs")
    print("Type 'exit' to quit | 'stats' for statistics | 'history' for past questions")
    print("=" * 50)


def display_stats(asked, matched, unknown):
    """Print the current session's chat statistics."""
    print("-" * 30)
    print("Chat Statistics")
    print(f"Questions Asked: {asked}")
    print(f"Successful Matches: {matched}")
    print(f"Unknown Questions: {unknown}")
    print("-" * 30)


def display_history(chat_history):
    """Print a numbered list of all questions asked so far."""
    if not chat_history:
        print("Bot: No questions have been asked yet.")
        return

    print("-" * 30)
    print("Chat History")
    for i, entry in enumerate(chat_history, start=1):
        print(f"{i}. {entry['question']}")
    print("-" * 30)


def chatbot_loop():
    """Main chat loop handling greetings, FAQs, stats, history, and exit."""
    exit_commands = {"exit", "quit", "goodbye"}
    faq_keys = list(FAQ_DATA.keys())
    preprocessed_faqs = [preprocess_text(q) for q in faq_keys]

    try:
        vectorizer, tfidf_matrix = build_vectorizer_and_matrix(preprocessed_faqs)
    except Exception as error:
        print(f"Bot: Failed to initialize chatbot due to an error: {error}")
        return

    display_welcome_message(len(faq_keys))

    questions_asked = successful_matches = unknown_questions = 0
    chat_history = []

    while True:
        try:
            user_input = input("\nYou: ")
        except (EOFError, KeyboardInterrupt):
            print("\nBot: Goodbye!")
            break

        if not user_input or not user_input.strip():
            print("Bot: Please type a question. (Type 'exit' to quit.)")
            continue

        normalized_input = user_input.strip().lower()

        if normalized_input in exit_commands:
            print("Bot: Goodbye! Thanks for chatting.")
            break

        if normalized_input == "stats":
            display_stats(questions_asked, successful_matches, unknown_questions)
            continue

        if normalized_input == "history":
            display_history(chat_history)
            continue

        try:
            response, was_successful = get_response(user_input, vectorizer, tfidf_matrix, faq_keys)
            print(response)

            questions_asked += 1
            if was_successful:
                successful_matches += 1
            else:
                unknown_questions += 1

            chat_history.append({"question": user_input, "response": response})
        except Exception as error:
            print(f"Bot: Oops, something went wrong while processing your question: {error}")
def get_bot_response(user_input):
    faq_keys = list(FAQ_DATA.keys())
    preprocessed_faqs = [preprocess_text(q) for q in faq_keys]

    vectorizer, tfidf_matrix = build_vectorizer_and_matrix(preprocessed_faqs)

    response, _ = get_response(
        user_input,
        vectorizer,
        tfidf_matrix,
        faq_keys
    )

    return response

if __name__ == "__main__":
    chatbot_loop()