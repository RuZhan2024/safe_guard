import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import { ApiError, api, type EventFilters } from "./client";
import type { CaregiverIn, CaregiverPatch, EventReview, SettingsIn } from "./types";

export const keys = {
  me: ["me"] as const,
  health: ["health"] as const,
  model: ["model"] as const,
  events: (f: EventFilters) => ["events", f] as const,
  event: (id: number) => ["event", id] as const,
  skeleton: (id: number) => ["skeleton", id] as const,
  settings: ["settings"] as const,
  caregivers: ["caregivers"] as const,
  replayClips: ["replay-clips"] as const,
};

export function useMe() {
  return useQuery({
    queryKey: keys.me,
    queryFn: async () => {
      try {
        return await api.me();
      } catch (e) {
        if (e instanceof ApiError && e.status === 401) return null;
        throw e;
      }
    },
    staleTime: 60_000,
  });
}

export function useLogin() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({ email, password }: { email: string; password: string }) =>
      api.login(email, password),
    onSuccess: (me) => qc.setQueryData(keys.me, me),
  });
}

export function useLogout() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: api.logout,
    onSettled: () => {
      qc.clear();
      qc.setQueryData(keys.me, null);
    },
  });
}

export const useHealth = () =>
  useQuery({ queryKey: keys.health, queryFn: api.health, refetchInterval: 30_000 });
export const useModel = () =>
  useQuery({ queryKey: keys.model, queryFn: api.model, staleTime: Infinity });
export const useEvents = (f: EventFilters) =>
  useQuery({ queryKey: keys.events(f), queryFn: () => api.events(f) });
export const useEvent = (id: number) =>
  useQuery({ queryKey: keys.event(id), queryFn: () => api.event(id) });
export const useSkeleton = (id: number) =>
  useQuery({ queryKey: keys.skeleton(id), queryFn: () => api.skeleton(id), retry: false });
export const useReplayClips = () =>
  useQuery({ queryKey: keys.replayClips, queryFn: api.replayClips, staleTime: Infinity });
export const useSettings = () => useQuery({ queryKey: keys.settings, queryFn: api.settings });
export const useCaregivers = () => useQuery({ queryKey: keys.caregivers, queryFn: api.caregivers });

export function useReview(id: number) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body: EventReview) => api.review(id, body),
    onSuccess: (ev) => {
      qc.setQueryData(keys.event(id), ev);
      void qc.invalidateQueries({ queryKey: ["events"] });
    },
  });
}

export function useSaveSettings() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body: SettingsIn) => api.saveSettings(body),
    onSuccess: (s) => qc.setQueryData(keys.settings, s),
  });
}

export function useCaregiverMutations() {
  const qc = useQueryClient();
  const refresh = () => void qc.invalidateQueries({ queryKey: keys.caregivers });
  return {
    add: useMutation({ mutationFn: (b: CaregiverIn) => api.addCaregiver(b), onSuccess: refresh }),
    update: useMutation({
      mutationFn: ({ id, body }: { id: number; body: CaregiverPatch }) =>
        api.updateCaregiver(id, body),
      onSuccess: refresh,
    }),
    remove: useMutation({
      mutationFn: (id: number) => api.deleteCaregiver(id),
      onSuccess: refresh,
    }),
    test: useMutation({ mutationFn: api.testNotification }),
  };
}
