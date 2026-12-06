CREATE TABLE IF NOT EXISTS prediction_logs (
    id BIGSERIAL PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    username TEXT,
    model_version TEXT,
    features JSONB NOT NULL,
    prediction SMALLINT NOT NULL CHECK (prediction IN (0, 1)),
    probability DOUBLE PRECISION NOT NULL CHECK (probability >= 0 AND probability <= 1)
);
CREATE INDEX IF NOT EXISTS idx_prediction_logs_created_at
    ON prediction_logs (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_prediction_logs_username
    ON prediction_logs (username);
CREATE INDEX IF NOT EXISTS idx_prediction_logs_prediction
    ON prediction_logs (prediction);
