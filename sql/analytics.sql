-- Named analytics queries, loaded by insights/queries.py. Each block starts with `-- name: <id>`.
-- Bind parameters use :name; list parameters (IN :neg) are expanded automatically.
-- Window frames are row-based on daily aggregates, so they assume roughly one row per day.

-- name: daily_emotion_volume
SELECT DATE(d.created_at) AS day, e.emotion, COUNT(*) AS n
FROM documents d
JOIN document_emotions e ON e.doc_id = d.doc_id AND e.run_id = :run_id
GROUP BY DATE(d.created_at), e.emotion
ORDER BY day, e.emotion;

-- name: emotion_trend_7d
-- Daily volume for one emotion with a 7-day moving average and week-over-week change.
WITH daily AS (
    SELECT DATE(d.created_at) AS day, e.emotion, COUNT(*) AS n
    FROM documents d
    JOIN document_emotions e ON e.doc_id = d.doc_id AND e.run_id = :run_id
    WHERE e.emotion = :emotion
    GROUP BY DATE(d.created_at), e.emotion
)
SELECT day, emotion, n,
       AVG(n) OVER (PARTITION BY emotion ORDER BY day ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) AS ma_7d,
       n - LAG(n, 7) OVER (PARTITION BY emotion ORDER BY day) AS wow_change
FROM daily
ORDER BY day;

-- name: emotion_spikes
-- Flags (day, emotion) pairs whose share of that day's documents is far above the trailing
-- 14-day baseline (z-score). Std-dev is built from AVG(x) and AVG(x*x) because SQLite has no STDDEV.
WITH daily_docs AS (
    SELECT DATE(created_at) AS day, COUNT(*) AS total
    FROM documents GROUP BY DATE(created_at)
),
daily_emo AS (
    SELECT DATE(d.created_at) AS day, e.emotion, COUNT(*) AS n
    FROM documents d
    JOIN document_emotions e ON e.doc_id = d.doc_id AND e.run_id = :run_id
    GROUP BY DATE(d.created_at), e.emotion
),
share AS (
    SELECT de.day, de.emotion, de.n, 1.0 * de.n / dd.total AS share
    FROM daily_emo de JOIN daily_docs dd ON dd.day = de.day
),
stats AS (
    SELECT day, emotion, n, share,
           AVG(share)         OVER w AS mu,
           AVG(share * share) OVER w AS mu2,
           COUNT(*)           OVER w AS n_prior
    FROM share
    WINDOW w AS (PARTITION BY emotion ORDER BY day ROWS BETWEEN 14 PRECEDING AND 1 PRECEDING)
),
scored AS (
    SELECT day, emotion, n, share, mu,
           (share - mu) / CASE WHEN mu2 - mu * mu > 1e-12 THEN SQRT(mu2 - mu * mu) END AS z,
           n_prior
    FROM stats
)
SELECT day, emotion, n, ROUND(share, 4) AS share, ROUND(mu, 4) AS baseline_share, ROUND(z, 2) AS z
FROM scored
WHERE n_prior >= 7 AND z >= :z_min
ORDER BY z DESC
LIMIT :limit;

-- name: emotion_by_source
SELECT d.source_name, e.emotion, COUNT(*) AS n,
       ROUND(1.0 * COUNT(*) / SUM(COUNT(*)) OVER (PARTITION BY d.source_name), 4) AS share_within_source
FROM documents d
JOIN document_emotions e ON e.doc_id = d.doc_id AND e.run_id = :run_id
GROUP BY d.source_name, e.emotion
ORDER BY d.source_name, n DESC;

-- name: top_topics_by_emotion
-- Top-N topics for each emotion using ROW_NUMBER() over grouped counts.
SELECT emotion, topic, n
FROM (
    SELECT e.emotion, t.label AS topic, COUNT(*) AS n,
           ROW_NUMBER() OVER (PARTITION BY e.emotion ORDER BY COUNT(*) DESC) AS rnk
    FROM document_emotions e
    JOIN document_topics dt ON dt.doc_id = e.doc_id AND dt.run_id = e.run_id
    JOIN topics t ON t.run_id = dt.run_id AND t.topic_id = dt.topic_id
    WHERE e.run_id = :run_id
    GROUP BY e.emotion, t.label
) ranked
WHERE rnk <= :top_n
ORDER BY emotion, n DESC;

-- name: negative_driver_topics
-- Which topics are most associated with negative emotions? Anti-join-style CTE + conditional rate.
WITH neg_docs AS (
    SELECT DISTINCT doc_id
    FROM document_emotions
    WHERE run_id = :run_id AND emotion IN :neg
)
SELECT t.label AS topic,
       COUNT(*) AS n_docs,
       COUNT(nd.doc_id) AS n_negative,
       ROUND(1.0 * COUNT(nd.doc_id) / COUNT(*), 4) AS negative_rate
FROM document_topics dt
JOIN topics t ON t.run_id = dt.run_id AND t.topic_id = dt.topic_id
LEFT JOIN neg_docs nd ON nd.doc_id = dt.doc_id
WHERE dt.run_id = :run_id
GROUP BY t.label
HAVING COUNT(*) >= :min_docs
ORDER BY negative_rate DESC;

-- name: emotion_cooccurrence
-- Which emotions appear together? Self-join on the same document (a.emotion < b.emotion avoids dupes).
SELECT a.emotion AS emotion_a, b.emotion AS emotion_b, COUNT(*) AS n
FROM document_emotions a
JOIN document_emotions b
  ON a.doc_id = b.doc_id AND a.run_id = b.run_id AND a.emotion < b.emotion
WHERE a.run_id = :run_id
GROUP BY a.emotion, b.emotion
ORDER BY n DESC
LIMIT :limit;
