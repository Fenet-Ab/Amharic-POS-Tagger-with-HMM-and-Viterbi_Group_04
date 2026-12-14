from collections import Counter, defaultdict


class MostFrequentTag:
    def fit(self, sentences):
        per_word = defaultdict(Counter)
        overall = Counter()
        for sent in sentences:
            for w, t in sent:
                per_word[w][t] += 1
                overall[t] += 1
        # Ties are broken by Counter order (first seen), which is deterministic.
        self.word_tag = {w: c.most_common(1)[0][0] for w, c in per_word.items()}
        self.default_tag = overall.most_common(1)[0][0]
        return self

    def tag(self, words):
        return [self.word_tag.get(w, self.default_tag) for w in words]
