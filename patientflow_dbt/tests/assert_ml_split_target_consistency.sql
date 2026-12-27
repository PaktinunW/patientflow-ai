
WITH source_data AS (

    SELECT
        appointment_id,
        no_show_flag

    FROM {{ ref('mart_ml_training_dataset') }}

),

split_data AS (

    SELECT
        appointment_id,
        dataset_split,
        no_show_flag

    FROM {{ ref('mart_ml_dataset_split') }}

),

target_validation AS (

    SELECT
        s.appointment_id,
        t.dataset_split,

        s.no_show_flag AS source_target,

        t.no_show_flag AS split_target

    FROM source_data AS s

    INNER JOIN split_data AS t
        ON s.appointment_id = t.appointment_id

)

SELECT *
FROM target_validation

WHERE source_target IS DISTINCT FROM split_target
    OR source_target IS NULL
    OR split_target IS NULL
    OR source_target NOT IN (0, 1)
    OR split_target NOT IN (0, 1)
