import logging
from typing import Optional

from seqeval.metrics import classification_report as seqeval_report
from seqeval.metrics import f1_score as seqeval_f1
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

logger = logging.getLogger(__name__)

class BaselineNER:
    """
    TF-IDF + Logistic Regression baseline for biomedical NER.
    Uses an n-gram context window to simulate local sequence awareness.
    """
    def __init__(self, context_window: int = 1, id2label: Optional[dict[int, str]] = None):
        self.context_window = context_window
        # Use character n-grams to handle OOV medical terms partially
        self.vectorizer = TfidfVectorizer(analyzer='word', ngram_range=(1, 3), max_features=50000)
        self.classifier = LogisticRegression(
            solver='lbfgs',
            max_iter=1000,
            class_weight='balanced' # Crucial: 'O' class dominates heavily
        )
        self.id2label = id2label or {0: "O", 1: "B-Disease", 2: "I-Disease"}

    def _prepare_token_features(
        self, sentences: list[list[str]], labels: list[list[int]] = None
    ) -> tuple[list[str], list[str], list[int]]:
        """
        Flattens sentences into individual tokens and creates a "context string"
        for each token to be passed to TF-IDF.
        """
        context_strings = []
        flat_labels = []
        sentence_lengths = []

        for i, sentence in enumerate(sentences):
            sentence_lengths.append(len(sentence))

            for j, token in enumerate(sentence):
                # Create a context window: [prev_word, current_word, next_word]
                start = max(0, j - self.context_window)
                end = min(len(sentence), j + self.context_window + 1)

                context = " ".join(sentence[start:end])
                context_strings.append(context)

                if labels is not None:
                    # Map integer label to BIO string immediately for easier evaluation later
                    flat_labels.append(self.id2label[labels[i][j]])

        return context_strings, flat_labels, sentence_lengths

    def train(self, train_sentences: list[list[str]], train_labels: list[list[int]]):
        """Trains the TF-IDF vectorizer and Logistic Regression classifier."""
        logger.info("Preparing training data features...")
        token_features, y_train, _ = self._prepare_token_features(train_sentences, train_labels)

        logger.info("Fitting TF-IDF Vectorizer...")
        train_matrix = self.vectorizer.fit_transform(token_features)

        logger.info("Training Logistic Regression...")
        self.classifier.fit(train_matrix, y_train)
        logger.info("Baseline training complete.")

    def predict(self, sentences: list[list[str]]) -> list[list[str]]:
        """Returns the BIO tag of every token."""
        token_features, _, sentence_lengths = self._prepare_token_features(sentences)
        tags = iter(self.classifier.predict(self.vectorizer.transform(token_features)).tolist())
        return [[next(tags) for _ in range(length)] for length in sentence_lengths]

    def evaluate(self, test_sentences: list[list[str]], test_labels: list[list[int]]):
        """Evaluates using both token-level and strict entity-level metrics."""
        y_test_seqs = [[self.id2label[label] for label in labels] for labels in test_labels]
        y_pred_seqs = self.predict(test_sentences)

        # 1. Token-Level Evaluation (Scikit-Learn)
        y_test_flat = [tag for tags in y_test_seqs for tag in tags]
        y_pred_flat = [tag for tags in y_pred_seqs for tag in tags]
        logger.info("\n=== Baseline: Token-Level Classification Report ===")
        print(classification_report(
            y_test_flat, y_pred_flat, labels=[tag for tag in self.id2label.values() if tag != "O"]
        ))

        # 2. Entity-Level Evaluation (Seqeval)
        logger.info("\n=== Baseline: Entity-Level Classification Report (Seqeval) ===")
        print(seqeval_report(y_test_seqs, y_pred_seqs))

        return seqeval_f1(y_test_seqs, y_pred_seqs)

# --- Execution Example ---
if __name__ == "__main__":
    # Mock usage assuming dataset is parsed into lists of lists
    # baseline = BaselineNER(context_window=1)
    # baseline.train(train_sentences, train_labels)
    # baseline.evaluate(test_sentences, test_labels)
    pass
