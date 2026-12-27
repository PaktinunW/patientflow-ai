WITH training_data AS (

    SELECT *
    FROM {{ ref('mart_ml_training_dataset') }}

),

split_assignment AS (

    SELECT
        appointment_id,
        patient_id,
        scheduled_at,
        appointment_date,
        no_show_flag,

        CASE
            WHEN appointment_date IS NULL
                THEN 'Invalid'

            WHEN appointment_date < '2016-05-25'
                THEN 'Training'

            WHEN appointment_date < '2016-06-02'
                THEN 'Validation'

            ELSE 'Testing'
        END AS dataset_split

    FROM training_data

),

validation_summary AS (

    SELECT
        COUNT(*) AS total_records,

        COUNT(DISTINCT appointment_id)
            AS unique_appointments,

        COUNT(*) - COUNT(DISTINCT appointment_id)
            AS duplicate_appointments,

        COUNT_IF(dataset_split = 'Training')
            AS training_records,

        COUNT_IF(dataset_split = 'Validation')
            AS validation_records,

        COUNT_IF(dataset_split = 'Testing')
            AS testing_records,

        COUNT_IF(dataset_split = 'Invalid')
            AS invalid_split_records,

        COUNT_IF(appointment_id IS NULL)
            AS missing_appointment_ids,

        COUNT_IF(
            scheduled_at IS NULL
            OR appointment_date IS NULL
            OR TO_DATE(scheduled_at) > appointment_date
        ) AS invalid_temporal_records,

        COUNT_IF(
            no_show_flag IS NULL
            OR no_show_flag NOT IN (0, 1)
        ) AS invalid_target_records,

        SUM(no_show_flag)
            AS total_no_shows

    FROM split_assignment

)

SELECT
    *,

    training_records
        + validation_records
        + testing_records
        AS total_assigned_records,

    CASE
        WHEN total_records = 110521
            AND total_records = unique_appointments
            AND duplicate_appointments = 0
            AND invalid_split_records = 0
            AND missing_appointment_ids = 0
            AND invalid_temporal_records = 0
            AND invalid_target_records = 0
            AND training_records = 71369
            AND validation_records = 17166
            AND testing_records = 21986
            AND total_no_shows = 22314
            THEN 'PASS'

        ELSE 'FAIL'

    END AS validation_status

FROM validation_summary