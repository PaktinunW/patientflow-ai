
WITH dataset AS (

    SELECT *
    FROM {{ ref('mart_ml_dataset_split') }}

),

training_patients AS (

    SELECT DISTINCT patient_id

    FROM dataset

    WHERE dataset_split = 'Training'

),

patient_classification AS (

    SELECT
        d.appointment_id,
        d.patient_id,
        d.dataset_split,
        d.no_show_flag,

        CASE
            WHEN t.patient_id IS NOT NULL
                THEN 'Seen in Training'
            ELSE 'Unseen in Training'
        END AS patient_exposure_status

    FROM dataset AS d

    LEFT JOIN training_patients AS t
        ON d.patient_id = t.patient_id

    WHERE d.dataset_split IN (
        'Validation',
        'Testing'
    )

)

SELECT
    dataset_split,
    patient_exposure_status,

    COUNT(*) AS total_appointments,

    COUNT(DISTINCT patient_id)
        AS total_patients,

    SUM(no_show_flag)
        AS total_no_shows,

    COUNT(*) - SUM(no_show_flag)
        AS total_attended,

    ROUND(
        100.0 * SUM(no_show_flag)
        / NULLIF(COUNT(*), 0),
        2
    ) AS no_show_rate_pct

FROM patient_classification

GROUP BY
    dataset_split,
    patient_exposure_status

ORDER BY
    CASE dataset_split
        WHEN 'Validation' THEN 1
        WHEN 'Testing' THEN 2
    END,
    patient_exposure_status
