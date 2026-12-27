
WITH source_data AS (

    SELECT *
    FROM {{ source('raw', 'appointments') }}

),

cleaned AS (

    SELECT
        CAST(PATIENTID AS VARCHAR) AS patient_id,
        APPOINTMENTID AS appointment_id,
        GENDER AS gender,
        SCHEDULEDDAY AS scheduled_at,
        TO_DATE(APPOINTMENTDAY) AS appointment_date,
        AGE AS age,
        NEIGHBOURHOOD AS neighbourhood,
        SCHOLARSHIP AS scholarship,
        HIPERTENSION AS hypertension,
        DIABETES AS diabetes,
        ALCOHOLISM AS alcoholism,
        HANDCAP AS handicap,
        SMS_RECEIVED AS sms_received,

        CASE
            WHEN UPPER(TRIM(NO_SHOW)) = 'YES' THEN 1
            WHEN UPPER(TRIM(NO_SHOW)) = 'NO' THEN 0
            ELSE NULL
        END AS no_show_flag

    FROM source_data

    WHERE AGE >= 0
      AND TO_DATE(APPOINTMENTDAY) >= TO_DATE(SCHEDULEDDAY)

)

SELECT *
FROM cleaned
