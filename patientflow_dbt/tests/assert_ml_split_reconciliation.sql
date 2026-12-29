WITH source_data AS (

    SELECT
        appointment_id,
        COUNT(*) AS record_count

    FROM {{ ref('mart_ml_prediction_eligibility') }}

    WHERE prediction_eligibility_status = 'Eligible'

        AND dataset_split IN (
            'Training',
            'Validation',
            'Testing'
        )

    GROUP BY appointment_id

),

split_data AS (

    SELECT
        appointment_id,
        COUNT(*) AS record_count

    FROM {{ ref('mart_ml_dataset_split') }}

    GROUP BY appointment_id

),

reconciliation AS (

    SELECT
        COALESCE(
            s.appointment_id,
            t.appointment_id
        ) AS appointment_id,

        COALESCE(s.record_count, 0)
            AS source_record_count,

        COALESCE(t.record_count, 0)
            AS split_record_count,

        CASE
            WHEN s.appointment_id IS NULL
                THEN 'Unexpected Appointment'

            WHEN t.appointment_id IS NULL
                THEN 'Missing Appointment'

            WHEN s.record_count <> t.record_count
                THEN 'Record Count Mismatch'

            WHEN t.record_count <> 1
                THEN 'Duplicate Appointment'

            ELSE 'Matched'

        END AS reconciliation_status

    FROM source_data AS s

    FULL OUTER JOIN split_data AS t
        ON s.appointment_id = t.appointment_id

)

SELECT *
FROM reconciliation

WHERE reconciliation_status <> 'Matched'