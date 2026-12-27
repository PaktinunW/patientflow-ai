
WITH dataset AS (

    SELECT
        patient_id,
        dataset_split

    FROM {{ ref('mart_ml_dataset_split') }}

),

training_patients AS (

    SELECT DISTINCT
        patient_id

    FROM dataset

    WHERE dataset_split = 'Training'

),

evaluation_patients AS (

    SELECT DISTINCT
        patient_id,
        dataset_split

    FROM dataset

    WHERE dataset_split IN (
        'Validation',
        'Testing'
    )

),

classified AS (

    SELECT
        e.patient_id,
        e.dataset_split,

        CASE
            WHEN t.patient_id IS NOT NULL
                THEN 'Seen in Training'
            ELSE 'Unseen in Training'
        END AS patient_exposure_status

    FROM evaluation_patients AS e

    LEFT JOIN training_patients AS t
        ON e.patient_id = t.patient_id

),

validation AS (

    SELECT
        patient_id,

        COUNT(DISTINCT patient_exposure_status)
            AS exposure_status_count

    FROM classified

    GROUP BY patient_id

)

SELECT *

FROM validation

WHERE exposure_status_count <> 1
    OR patient_id IS NULL
