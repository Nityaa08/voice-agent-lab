-- Kept to the SQL that PostgreSQL and SQLite both accept.

CREATE TABLE calls (
    call_id     text PRIMARY KEY,
    external_id text,  -- the telephony provider's id, if there is one
    started_at  timestamptz NOT NULL,
    ended_at    timestamptz,
    end_reason  text
);

CREATE TABLE turns (
    call_id               text NOT NULL REFERENCES calls (call_id) ON DELETE CASCADE,
    turn_no               integer NOT NULL CHECK (turn_no > 0),
    recorded_at           timestamptz NOT NULL,
    outcome               text NOT NULL,
    user_text             text NOT NULL,
    agent_text            text NOT NULL,
    endpoint_ms           double precision,
    stt_ms                double precision,
    llm_first_token_ms    double precision,
    llm_first_sentence_ms double precision,
    tts_first_audio_ms    double precision,
    playout_ms            double precision,
    total_ms              double precision,
    PRIMARY KEY (call_id, turn_no)
);

-- recent calls, and purging old ones
CREATE INDEX calls_started_at ON calls (started_at);
-- finding a call from the provider's id
CREATE INDEX calls_external_id ON calls (external_id) WHERE external_id IS NOT NULL;
-- latency over a time window
CREATE INDEX turns_recorded_at ON turns (recorded_at);
