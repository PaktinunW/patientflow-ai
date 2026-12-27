
{{ config(materialized='table') }}

WITH training_data AS (

    SELECT *
    FROM {{ ref('mart_ml_training_dataset') }}

),

split_assignment AS (

    SELECT
        *,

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

)

SELECT *
FROM split_assignment
