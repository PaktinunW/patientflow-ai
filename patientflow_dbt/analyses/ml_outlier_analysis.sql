WITH training_data AS (

    SELECT *
    FROM {{ ref('mart_ml_training_dataset') }}

),

validation AS (

    SELECT
        COUNT(*)::NUMBER(38,0)
            AS total_records,

        COALESCE(COUNT_IF(age < 0), 0)::NUMBER(38,0)
            AS invalid_negative_age,

        COALESCE(COUNT_IF(age > 100), 0)::NUMBER(38,0)
            AS age_above_100,

        COALESCE(COUNT_IF(age = 0), 0)::NUMBER(38,0)
            AS age_zero,

        COALESCE(COUNT_IF(waiting_days < 0), 0)::NUMBER(38,0)
            AS invalid_waiting_days,

        COALESCE(COUNT_IF(waiting_days > 30), 0)::NUMBER(38,0)
            AS waiting_above_30_days,

        COALESCE(COUNT_IF(waiting_days > 90), 0)::NUMBER(38,0)
            AS waiting_above_90_days,

        COALESCE(COUNT_IF(waiting_days > 150), 0)::NUMBER(38,0)
            AS waiting_above_150_days,

        COALESCE(COUNT_IF(scheduled_hour NOT BETWEEN 0 AND 23), 0)::NUMBER(38,0)
            AS invalid_scheduled_hour,

        COALESCE(COUNT_IF(appointment_month NOT BETWEEN 1 AND 12), 0)::NUMBER(38,0)
            AS invalid_appointment_month,

        COALESCE(COUNT_IF(handicap NOT BETWEEN 0 AND 4), 0)::NUMBER(38,0)
            AS invalid_handicap,

        COALESCE(COUNT_IF(chronic_condition_count NOT BETWEEN 0 AND 2), 0)::NUMBER(38,0)
            AS invalid_chronic_condition_count,

        COALESCE(COUNT_IF(no_show_flag NOT IN (0, 1)), 0)::NUMBER(38,0)
            AS invalid_target

    FROM training_data

)

SELECT *
FROM validation

UNPIVOT (
    record_count FOR validation_metric IN (
        total_records,
        invalid_negative_age,
        age_above_100,
        age_zero,
        invalid_waiting_days,
        waiting_above_30_days,
        waiting_above_90_days,
        waiting_above_150_days,
        invalid_scheduled_hour,
        invalid_appointment_month,
        invalid_handicap,
        invalid_chronic_condition_count,
        invalid_target
    )
)