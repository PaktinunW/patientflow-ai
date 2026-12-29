WITH dataset AS (

    SELECT
        appointment_id,
        patient_id,
        dataset_split,
        no_show_flag

    FROM {{ ref('mart_ml_dataset_split') }}

),

training_patients AS (

    SELECT DISTINCT patient_id

    FROM dataset

    WHERE dataset_split = 'Training'

),

evaluation_dataset AS (

    SELECT *

    FROM dataset

    WHERE dataset_split IN (
        'Validation',
        'Testing'
    )

),

classified AS (

    SELECT
        e.appointment_id,
        e.patient_id,
        e.dataset_split,
        e.no_show_flag,

        CASE
            WHEN t.patient_id IS NOT NULL
                THEN 'Seen in Training'
            ELSE 'Unseen in Training'
        END AS patient_exposure_status

    FROM evaluation_dataset AS e

    LEFT JOIN training_patients AS t
        ON e.patient_id = t.patient_id

),

expected AS (

    SELECT
        dataset_split,

        COUNT(*) AS expected_records,

        COUNT(DISTINCT patient_id)
            AS expected_patients,

        SUM(no_show_flag)
            AS expected_no_shows

    FROM evaluation_dataset

    GROUP BY dataset_split

),

actual AS (

    SELECT
        dataset_split,

        COUNT(*) AS actual_records,

        COUNT(DISTINCT appointment_id)
            AS unique_appointments,

        COUNT(DISTINCT patient_id)
            AS actual_patients,

        SUM(no_show_flag)
            AS actual_no_shows,

        COUNT_IF(
            patient_exposure_status IS NULL
            OR patient_exposure_status NOT IN (
                'Seen in Training',
                'Unseen in Training'
            )
        ) AS invalid_classifications

    FROM classified

    GROUP BY dataset_split

)

SELECT
    COALESCE(e.dataset_split, a.dataset_split)
        AS dataset_split,

    e.expected_records,
    a.actual_records,
    a.unique_appointments,
    e.expected_patients,
    a.actual_patients,
    e.expected_no_shows,
    a.actual_no_shows,
    a.invalid_classifications

FROM expected AS e

FULL OUTER JOIN actual AS a
    ON e.dataset_split = a.dataset_split

WHERE e.dataset_split IS NULL
    OR a.dataset_split IS NULL
    OR e.expected_records <> a.actual_records
    OR a.actual_records <> a.unique_appointments
    OR e.expected_patients <> a.actual_patients
    OR e.expected_no_shows <> a.actual_no_shows
    OR COALESCE(a.invalid_classifications, 0) <> 0