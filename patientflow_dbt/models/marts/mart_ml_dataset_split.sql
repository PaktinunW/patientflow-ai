{{ config(materialized='table') }}

WITH eligible_dataset AS (

    SELECT *

    FROM {{ ref('mart_ml_prediction_eligibility') }}

    WHERE prediction_eligibility_status = 'Eligible'

        AND dataset_split IN (
            'Training',
            'Validation',
            'Testing'
        )

)

SELECT *
FROM eligible_dataset