WITH training_data AS (

    SELECT *
    FROM {{ ref('mart_ml_training_dataset') }}

)

SELECT
    MIN(TO_DATE(scheduled_at))
        AS earliest_scheduled_date,

    MAX(TO_DATE(scheduled_at))
        AS latest_scheduled_date,

    MIN(appointment_date)
        AS earliest_appointment_date,

    MAX(appointment_date)
        AS latest_appointment_date,

    COUNT(DISTINCT TO_DATE(scheduled_at))
        AS distinct_scheduling_days,

    COUNT(DISTINCT appointment_date)
        AS distinct_appointment_days,

    COUNT(DISTINCT patient_id)
        AS total_patients,

    COUNT(*)
        AS total_appointments

FROM training_data