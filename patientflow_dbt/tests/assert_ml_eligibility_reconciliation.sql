WITH source_data AS (

    SELECT
        appointment_id,
        COUNT(*) AS record_count

    FROM {{ ref('mart_ml_training_dataset') }}

    GROUP BY appointment_id

),

eligibility_data AS (

    SELECT
        appointment_id,
        COUNT(*) AS record_count

    FROM {{ ref('mart_ml_prediction_eligibility') }}

    GROUP BY appointment_id

),

reconciliation AS (

    SELECT
        COALESCE(
            s.appointment_id,
            e.appointment_id
        ) AS appointment_id,

        COALESCE(s.record_count, 0)
            AS source_record_count,

        COALESCE(e.record_count, 0)
            AS eligibility_record_count,

        CASE
            WHEN s.appointment_id IS NULL
                THEN 'Unexpected Appointment'

            WHEN e.appointment_id IS NULL
                THEN 'Missing Appointment'

            WHEN s.record_count <> e.record_count
                THEN 'Record Count Mismatch'

            WHEN e.record_count <> 1
                THEN 'Duplicate Appointment'

            ELSE 'Matched'

        END AS reconciliation_status

    FROM source_data AS s

    FULL OUTER JOIN eligibility_data AS e
        ON s.appointment_id = e.appointment_id

)

SELECT *
FROM reconciliation

WHERE reconciliation_status <> 'Matched'