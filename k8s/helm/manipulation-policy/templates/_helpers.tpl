{{- define "mp.fullname" -}}
{{ .Release.Name }}-policy-server
{{- end -}}

{{- define "mp.selectorLabels" -}}
app: {{ include "mp.fullname" . }}
{{- end -}}

{{- define "mp.labels" -}}
{{ include "mp.selectorLabels" . }}
app.kubernetes.io/name: policy-server
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
helm.sh/chart: {{ .Chart.Name }}-{{ .Chart.Version }}
team: {{ .Values.team | default .Release.Namespace }}
{{- end -}}

{{- define "mp.checkpointFile" -}}
{{ .Values.checkpoint.mountPath }}/{{ .Values.checkpoint.fileName }}
{{- end -}}
