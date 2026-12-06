-- Recent prediction history
SELECT id, created_at, username, prediction, probability, model_version
FROM prediction_logs ORDER BY created_at DESC LIMIT 20;

-- Summary metrics
SELECT COUNT(*) AS total_predictions,
       AVG(probability) AS average_probability,
       SUM(CASE WHEN prediction = 1 THEN 1 ELSE 0 END) AS predicted_admitted
FROM prediction_logs;

-- Prediction counts by user
SELECT username, COUNT(*) AS prediction_count
FROM prediction_logs GROUP BY username ORDER BY prediction_count DESC;

-- Daily prediction volume
SELECT DATE(created_at) AS prediction_date, COUNT(*) AS total
FROM prediction_logs GROUP BY DATE(created_at) ORDER BY prediction_date DESC;

-- Metrics by model version
SELECT model_version, COUNT(*) AS total, AVG(probability) AS average_probability
FROM prediction_logs GROUP BY model_version ORDER BY model_version;
