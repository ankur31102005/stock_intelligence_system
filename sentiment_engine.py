try:
    from transformers import pipeline
    import torch
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False

class SentimentEngine:
    def __init__(self):
        # Using a sentiment analysis pipeline
        if not HAS_TRANSFORMERS:
            self.active = False
            return

        try:
            self.analyzer = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
            self.active = True
        except Exception as e:
            print(f"Error initializing BERT: {e}")
            self.active = False

    def analyze_sentiment(self, text_list):
        """
        Analyze a list of news headlines.
        Returns a summary score: Average of positive vs negative.
        """
        if not self.active:
            return "BERT model not loaded."

        results = self.analyzer(text_list)
        
        scores = []
        for res in results:
            # Convert label to score: POSITIVE -> 1, NEGATIVE -> -1
            score = res['score'] if res['label'] == 'POSITIVE' else -res['score']
            scores.append(score)
            
        avg_score = sum(scores) / len(scores) if scores else 0
        
        sentiment_label = "Neutral"
        if avg_score > 0.1:
            sentiment_label = "Positive"
        elif avg_score < -0.1:
            sentiment_label = "Negative"
            
        return {
            "score": round(avg_score, 2),
            "label": sentiment_label,
            "details": results
        }

if __name__ == "__main__":
    se = SentimentEngine()
    news = ["Stock prices are soaring today!", "Market crash looms as inflation rises."]
    print(se.analyze_sentiment(news))
