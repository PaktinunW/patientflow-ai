WITH dataset AS (

    SELECT
        appointment_date,
        prediction_at,
        dataset_split

    FROM {{ ref('mart_ml_dataset_split') }}

),

partition_boundaries AS (

    SELECT
        dataset_split,

        COUNT(*) AS total_records,

        DATEADD(
            'day',
            1,
            MAX(appointment_date)
        )::TIMESTAMP_NTZ AS assumed_label_available_at,

        MIN(prediction_at)
            AS earliest_prediction_at

    FROM dataset

    GROUP BY dataset_split

),

required_transitions AS (

    SELECT
        'Training' AS previous_split,
        'Validation' AS next_split

    UNION ALL

    SELECT
        'Validation',
        'Testing'

),

temporal_validation AS (

    SELECT
        r.previous_split,
        r.next_split,

        p.total_records AS previous_records,
        n.total_records AS next_records,

        p.assumed_label_available_at,
        n.earliest_prediction_at

    FROM required_transitions AS r

    LEFT JOIN partition_boundaries AS p
        ON r.previous_split = p.dataset_split

    LEFT JOIN partition_boundaries AS n
        ON r.next_split = n.dataset_split

)

SELECT *
FROM temporal_validation

WHERE COALESCE(previous_records, 0) = 0

    OR COALESCE(next_records, 0) = 0

    OR assumed_label_available_at IS NULL

    OR earliest_prediction_at IS NULL

    OR assumed_label_available_at > earliest_prediction_at