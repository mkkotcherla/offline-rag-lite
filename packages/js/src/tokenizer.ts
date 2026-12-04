/**
 * Built-in lexical tokenizer and Okapi BM25 scorer.
 * Preserves exact codes, IDs, and alphanumeric identifiers (e.g., ERR-404, SKU_123).
 */

const TOKEN_REGEX = /[\p{L}\p{N}]+(?:[-_][\p{L}\p{N}]+)*/gu;

export function tokenize(text: string): string[] {
  const matches = text.toLowerCase().match(TOKEN_REGEX);
  if (!matches) return [];

  const tokens: string[] = [];
  for (const m of matches) {
    tokens.push(m);
    // Also index sub-parts of hyphen/underscore codes so both "err-404" and "404" match
    if (m.includes('-') || m.includes('_')) {
      const parts = m.split(/[-_]+/).filter(Boolean);
      if (parts.length > 1) {
        for (const p of parts) {
          tokens.push(p);
        }
      }
    }
  }
  return tokens;
}

export interface BM25Document {
  id: string;
  tokens: string[];
}

export interface BM25Options {
  k1?: number;
  b?: number;
}

/**
 * Computes Okapi BM25 scores for a query against a corpus of tokenized documents.
 * Returns a Map from document id to BM25 score (only docs with score > 0).
 */
export function scoreBM25(
  query: string,
  docs: BM25Document[],
  options: BM25Options = {}
): Map<string, number> {
  const k1 = options.k1 ?? 1.5;
  const b = options.b ?? 0.75;
  const scores = new Map<string, number>();

  const queryTokens = tokenize(query);
  if (queryTokens.length === 0 || docs.length === 0) {
    return scores;
  }

  const uniqueQueryTokens = Array.from(new Set(queryTokens));
  const N = docs.length;

  let totalLen = 0;
  const docFreq = new Map<string, number>();

  for (const doc of docs) {
    totalLen += doc.tokens.length;
    const seen = new Set<string>();
    for (const tok of doc.tokens) {
      if (!seen.has(tok)) {
        seen.add(tok);
        docFreq.set(tok, (docFreq.get(tok) ?? 0) + 1);
      }
    }
  }

  const avgdl = totalLen / N || 1;

  for (const doc of docs) {
    const dl = doc.tokens.length;
    if (dl === 0) continue;

    // Term frequency map for this doc (only for query tokens)
    const tf = new Map<string, number>();
    for (const tok of doc.tokens) {
      tf.set(tok, (tf.get(tok) ?? 0) + 1);
    }

    let score = 0;
    for (const qTok of uniqueQueryTokens) {
      const freq = tf.get(qTok) ?? 0;
      if (freq === 0) continue;

      const df = docFreq.get(qTok) ?? 0;
      // Standard Robertson-Sparck Jones IDF with +1 smoothing so single-doc corpora stay positive
      const idf = Math.log(1 + (N - df + 0.5) / (df + 0.5));
      const numerator = freq * (k1 + 1);
      const denominator = freq + k1 * (1 - b + b * (dl / avgdl));
      score += idf * (numerator / denominator);
    }

    if (score > 0) {
      scores.set(doc.id, score);
    }
  }

  return scores;
}
