// Named aliases for the API schema generated from the backend (npm run api:types).
import type { components } from "./schema";

type S = components["schemas"];
export type Health = S["Health"];
export type Me = S["Me"];
export type ModelInfo = S["ModelInfo"];
export type SessionIn = S["SessionIn"];
export type SessionOut = S["SessionOut"];
export type EventOut = S["EventOut"];
export type EventPage = S["EventPage"];
export type EventReview = S["EventReview"];
export type ReviewStatus = S["ReviewStatus"];
export type Skeleton = S["Skeleton"];
export type SkeletonFrame = S["SkeletonFrame"];
export type SettingsOut = S["SettingsOut"];
export type SettingsIn = S["SettingsIn"];
export type CaregiverIn = S["CaregiverIn"];
export type CaregiverOut = S["CaregiverOut"];
export type CaregiverPatch = S["CaregiverPatch"];
export type TestResult = S["TestResult"];
export type ReplayClip = S["ReplayClip"];
export type SessionClosed = S["SessionClosed"];
