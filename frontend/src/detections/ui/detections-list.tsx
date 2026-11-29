import { useDetections } from '../api/get-detections'
import { useDetectionStream } from '../api/use-detection-stream'

export const DetectionsList = () => {
  const detectionQuery = useDetections()
  useDetectionStream(detectionQuery.isSuccess)

  if (detectionQuery.isPending) {
    return <div>Loading...</div>
  }

  if (detectionQuery.isError) {
    const message =
      detectionQuery.error instanceof Error ? detectionQuery.error.message : 'Unknown error'
    return <div>Error: {message}</div>
  }

  if (detectionQuery.data.length === 0) {
    return <div>No detections found</div>
  }

  return (
    <ul>
      {detectionQuery.data.map((detection) => (
        <li key={detection.id}>
          <div>{detection.camera_id}</div>
          <div>{detection.detections.label}</div>
          <div>{detection.detections.confidence}</div>
          <div>{new Date(detection.created_at).toLocaleString()}</div>
        </li>
      ))}
    </ul>
  )
}
