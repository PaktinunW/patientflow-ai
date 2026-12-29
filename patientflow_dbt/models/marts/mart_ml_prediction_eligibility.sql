{{ config(materialized='table') }}

WITH source_data AS (

    SELECT *
    FROM {{ ref('mart_ml_training_dataset') }}

),

prediction_timestamp AS (

    SELECT
        *,

        DATEADD(
            'hour',
            8,
            DATEADD(
                'day',
                -1,
                appointment_date
            )::TIMESTAMP_NTZ
        ) AS prediction_at

    FROM source_data

),

eligibility AS (

    SELECT
        *,

        CASE
            WHEN scheduled_at IS NULL
                OR appointment_date IS NULL
                THEN 'Invalid'

            WHEN scheduled_at > prediction_at
                THEN 'Late Booking'

            ELSE 'Eligible'

        END AS prediction_eligibility_status

    FROM prediction_timestamp

),


split_assignment AS (

    SELECT
        *,

        CASE
            WHEN prediction_eligibility_status = 'Invalid'
                THEN 'Invalid'

            WHEN prediction_eligibility_status = 'Late Booking'
                THEN 'Late Booking'

            WHEN appointment_date < '2016-05-24'
                THEN 'Training'

            WHEN appointment_date = '2016-05-24'
                THEN 'Boundary Gap'

            WHEN appointment_date < '2016-06-01'
                THEN 'Validation'

            WHEN appointment_date = '2016-06-01'
                THEN 'Boundary Gap'

            ELSE 'Testing'

        END AS dataset_split

    FROM eligibility

)

SELECT *
FROM split_assignment