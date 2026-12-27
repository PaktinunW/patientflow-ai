WITH source_summary AS (

    SELECT
        COUNT(*) AS total_records,
        SUM(no_show_flag) AS total_no_shows

    FROM {{ ref('fct_appointments') }}

    WHERE no_show_flag IN (0, 1)

),

ml_summary AS (

    SELECT
        COUNT(*) AS total_records,
        SUM(no_show_flag) AS total_no_shows

    FROM {{ ref('mart_ml_training_dataset') }}

)

SELECT
    s.total_records AS source_records,
    m.total_records AS ml_records,
    s.total_no_shows AS source_no_shows,
    m.total_no_shows AS ml_no_shows

FROM source_summary s
CROSS JOIN ml_summary m

WHERE s.total_records != m.total_records
    OR s.total_no_shows != m.total_no_shows