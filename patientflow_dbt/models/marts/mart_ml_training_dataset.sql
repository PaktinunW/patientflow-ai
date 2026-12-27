WITH appointments AS (

    SELECT *
    FROM {{ ref('fct_appointments') }}

),

ml_dataset AS (

    SELECT
        appointment_id,
        patient_id,
        scheduled_at,
        appointment_date,

        -- Demographic features
        age,
        gender,
        neighbourhood,
        scholarship,

        -- Health-related features
        hypertension,
        diabetes,
        alcoholism,
        handicap,
        chronic_condition_count,
        has_chronic_condition,

        -- Scheduling features
        waiting_days,
        age_group,
        appointment_weekday,
        appointment_month,
        scheduled_hour,
        same_day_appointment,

        -- Target variable
        no_show_flag

    FROM appointments

    WHERE no_show_flag IN (0, 1)

)

SELECT *
FROM ml_dataset