WITH validated AS (

    SELECT
        patient_id,
        patient_segment,

        CASE
            WHEN total_appointments = 1
                THEN 'Limited History'

            WHEN total_no_shows = 0
                THEN 'Consistent Attendance'

            WHEN 100.0 * total_no_shows
                 / NULLIF(total_appointments, 0) < 25
                THEN 'Low No-Show'

            WHEN 100.0 * total_no_shows
                 / NULLIF(total_appointments, 0) < 50
                THEN 'Moderate No-Show'

            ELSE 'High No-Show'

        END AS expected_segment

    FROM {{ ref('mart_patient_segmentation') }}

)

SELECT *
FROM validated

WHERE patient_segment
      IS DISTINCT FROM expected_segment