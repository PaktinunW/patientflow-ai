
WITH split_counts AS (

    SELECT
        COUNT(*) AS total_records,

        COUNT_IF(dataset_split = 'Training')
            AS training_records,

        COUNT_IF(dataset_split = 'Validation')
            AS validation_records,

        COUNT_IF(dataset_split = 'Testing')
            AS testing_records,

        COUNT_IF(
            dataset_split IS NULL
            OR dataset_split NOT IN (
                'Training',
                'Validation',
                'Testing'
            )
        ) AS invalid_split_records

    FROM {{ ref('mart_ml_dataset_split') }}

)

SELECT *
FROM split_counts

WHERE total_records <> 110521
    OR COALESCE(training_records, 0) <> 71369
    OR COALESCE(validation_records, 0) <> 17166
    OR COALESCE(testing_records, 0) <> 21986
    OR COALESCE(invalid_split_records, 0) <> 0
