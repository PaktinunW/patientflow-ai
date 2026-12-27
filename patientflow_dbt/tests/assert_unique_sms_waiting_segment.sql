SELECT
    segment_order,
    sms_received,
    COUNT(*) AS record_count

FROM {{ ref('mart_sms_adjusted_analysis') }}

GROUP BY
    segment_order,
    sms_received

HAVING COUNT(*) > 1